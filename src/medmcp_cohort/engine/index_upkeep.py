"""Keep the files next to a series index current: rebuild it, and archive what it superseded.

A rehearsal (R3, U5) showed why refusing a stale index is not enough: the tools
said "stale, re-run index_dataset", and the model read the old
``dataset_summary.json`` and an old ``<name>_confirmed.csv`` from the same
``.medmcp`` folder instead and reported them as current. So:

- a query tool that finds a stale index rebuilds it in the same call when the
  folder is small enough (:data:`AUTO_REINDEX_MAX_FILES`), and says so;
- the old index, everything computed from it and every selection, review or
  confirmation made against another index is moved to
  ``<index folder>/archive/<UTC time>_<what>/`` with an ``ARCHIVED.txt`` saying
  why, so no file left in the index folder is out of date;
- archived summaries and confirmations are marked: a summary carries
  ``stale: true`` and an "OUT OF DATE" note, a confirmation loses the marker
  the core binds a roll-out to.

Only files the stack provably wrote are moved, deleted or marked
(:mod:`medmcp_cohort.engine.written`); a file of the user's with a matching name,
or one of the stack's the user changed since, is left in place and named.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, cast

from medmcp_cohort.engine.dataset_index import (
    INDEX_DIRNAME,
    INDEX_FILENAME,
    INDEX_SCHEMA_VERSION,
    SUMMARY_FILENAME,
    TABLES_FILENAME,
)
from medmcp_cohort.engine.index_freshness import (
    FINGERPRINT_BUDGET_S,
    NOT_CHECKED,
    STALE,
    folder_fingerprint,
    index_status,
)
from medmcp_cohort.engine.written import (
    forget,
    is_own,
    left_in_place_note,
    record_written,
    split_own,
    was_written,
)

#: A stale index is rebuilt inside a query call when its folder holds at most this
#: many files (counted by the cheap fingerprint walk). Indexing reads headers only,
#: about 1-5 ms per file on the open test datasets (9,155 DICOM files of dcm_qa in
#: 12.5 s), so 20,000 files stay well within a minute or two, far below the
#: core's 15-minute tool timeout.
AUTO_REINDEX_MAX_FILES: Final = 20_000
#: Environment variable that overrides :data:`AUTO_REINDEX_MAX_FILES` (0 turns
#: automatic rebuilding off).
AUTO_REINDEX_ENV: Final = "MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES"
#: Sub-folder of the index folder that holds superseded files.
ARCHIVE_DIRNAME: Final = "archive"
#: Written into every archive folder.
ARCHIVE_README: Final = "ARCHIVED.txt"
PROBLEMS_FILENAME: Final = "index_problems.csv"

#: Files written from the index by the query tools (summarize_dataset,
#: query_index, check_dataset, identify_body_regions, pixel_second_opinion).
DERIVED_FILENAMES: Final = (
    "sessions.csv",
    "availability.csv",
    "session_intervals.csv",
    "sessions_without_date.csv",
    "missing_required.csv",
    "query_groups.csv",
    "discrepancies.csv",
    "pixel_hints.csv",
    "pixel_regions.csv",
)
DERIVED_PATTERNS: Final = ("groups_by_*.csv",)
#: Files index_dataset writes besides the index and its summary.
INDEX_SIDE_PATTERNS: Final = ("key_values_*.csv", "json_table_*.csv")
#: The files of one selection ``<name>``: select_series, review_selection and
#: confirm_selection outputs.
CONFIRMED_SUFFIXES: Final = ("_confirmed.csv", "_confirmed.json")
#: A review (a draft; also the names of reviews before rule version 4) and the
#: confirmation made from it.
REVIEW_SUFFIXES: Final = (
    "_review_DRAFT.csv",
    "_review_DRAFT.html",
    "_review_DRAFT.json",
    "_review.csv",
    "_review.html",
    "_review.json",
    *CONFIRMED_SUFFIXES,
)
SELECTION_SUFFIXES: Final = ("_series.csv", "_criteria.json", *REVIEW_SUFFIXES)
#: Records that name the index a selection was made from.
_RECORD_SUFFIXES: Final = (
    "_criteria.json",
    "_review_DRAFT.json",
    "_review.json",
    "_confirmed.json",
)

_STALE_PREFIX: Final = "OUT OF DATE"


def auto_reindex_limit() -> int:
    """The file count up to which a stale index is rebuilt automatically."""
    raw = os.environ.get(AUTO_REINDEX_ENV, "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return AUTO_REINDEX_MAX_FILES


def sha256_bytes(data: bytes) -> str:
    """SHA-256 of *data*."""
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str | None:
    """SHA-256 of a file, or None when it is missing."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> datetime:
    return datetime.now(tz=UTC)


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y%m%dT%H%M%SZ")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        loaded: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else None


# --------------------------------------------------------------------------- #
# Which files are out of date
# --------------------------------------------------------------------------- #


def _globbed(folder: Path, patterns: Iterable[str]) -> list[Path]:
    return sorted({path for pattern in patterns for path in folder.glob(pattern) if path.is_file()})


def index_files(folder: Path) -> list[Path]:
    """The index, its summary and the side files index_dataset wrote into *folder*."""
    named = [
        folder / name
        for name in (INDEX_FILENAME, SUMMARY_FILENAME, PROBLEMS_FILENAME, TABLES_FILENAME)
    ]
    return [path for path in named if path.is_file()] + _globbed(folder, INDEX_SIDE_PATTERNS)


def derived_files(folder: Path) -> list[Path]:
    """Files the query tools computed from the index in *folder*."""
    named = [folder / name for name in DERIVED_FILENAMES]
    return [path for path in named if path.is_file()] + _globbed(folder, DERIVED_PATTERNS)


def selection_family(
    folder: Path, stem: str, suffixes: Iterable[str] = SELECTION_SUFFIXES
) -> list[Path]:
    """The existing files of selection *stem* in *folder*."""
    return [
        folder / f"{stem}{suffix}" for suffix in suffixes if (folder / f"{stem}{suffix}").is_file()
    ]


def _recorded_index(record: dict[str, Any]) -> tuple[str, str]:
    """``(index path, index sha256)`` a selection, review or confirmation record names."""
    if "index_path" in record or "index_sha256" in record:  # <name>_criteria.json
        return str(record.get("index_path") or ""), str(record.get("index_sha256") or "")
    info = record.get("index")
    if isinstance(info, dict):
        index = cast("dict[str, Any]", info)
        return str(index.get("path") or ""), str(index.get("sha256") or "")
    return "", ""


def _same_file(a: str, b: Path) -> bool:
    if not a:
        return False
    try:
        return Path(a).resolve() == b.resolve()
    except OSError:
        return False


def superseded_selections(
    folder: Path, index_csv: Path, current_sha: str | None
) -> dict[str, list[Path]]:
    """Selections in *folder* made against another version of *index_csv*.

    A selection, review or confirmation record that names *index_csv* (or no
    index at all) with a hash other than *current_sha* belongs to an index that
    no longer exists; its whole family (manifest, criteria, review,
    confirmation) is out of date. So is a record naming an index file that is
    gone. Records naming another existing index are left alone.

    Only a record this stack wrote decides for its family. A record it did not
    write (or that was changed since) decides nothing: its family is returned
    without the stack's own files, so that only the user's are named, and
    :func:`archive_files` leaves those in place.

    Returns:
        ``{stem: [files]}``.
    """
    stems: dict[str, list[Path]] = {}
    decided: set[str] = set()  # stems decided by a record of the stack's
    for suffix in _RECORD_SUFFIXES:
        for record_path in sorted(folder.glob(f"*{suffix}")):
            stem = record_path.name.removesuffix(suffix)
            if stem in decided or not stem:
                continue
            record = _read_json(record_path)
            if record is None:
                continue
            path, digest = _recorded_index(record)
            if path and not _same_file(path, index_csv) and Path(path).is_file():
                continue  # made against another index that still exists
            if current_sha is not None and digest == current_sha:
                continue
            family = selection_family(folder, stem)
            if is_own(record_path):
                stems[stem] = family
                decided.add(stem)
            elif stem not in stems:
                stems[stem] = [file for file in family if not is_own(file)]
    return stems


# --------------------------------------------------------------------------- #
# Archiving
# --------------------------------------------------------------------------- #


@dataclass
class Archived:
    """Files moved out of an index folder, and those left in place as not the stack's."""

    folder: Path | None
    files: list[str] = field(default_factory=list)
    left: list[str] = field(default_factory=list)
    #: Of :attr:`files`: the stack's files changed since, moved as they are.
    changed: list[str] = field(default_factory=list)

    def sentence(self) -> str:
        """``N files moved to <folder>``, or ``""`` when nothing was moved."""
        if not self.files:
            return ""
        changed = (
            f" ({', '.join(self.changed)} had been changed after this stack wrote them and "
            "were moved as they are, not overwritten)"
            if self.changed
            else ""
        )
        return f"{len(self.files)} file(s) moved to {self.folder}{changed}"

    def merge(self, other: Archived) -> None:
        """Add what *other* moved into the same archive folder, and what it left."""
        self.folder = self.folder or other.folder
        self.files.extend(other.files)
        self.left.extend(other.left)
        self.changed.extend(other.changed)


def new_archive_dir(index_dir: Path, label: str) -> Path:
    """A fresh ``<index_dir>/archive/<UTC time>_<label>`` folder."""
    base = index_dir / ARCHIVE_DIRNAME
    name = f"{_stamp(_now())}_{label}"
    folder, n = base / name, 1
    while folder.exists():
        n += 1
        folder = base / f"{name}-{n}"
    folder.mkdir(parents=True)
    return folder


def mark_summary_stale(summary_path: Path, reason: str, current: str) -> None:
    """Rewrite a superseded ``dataset_summary.json`` so a raw read says it is out of date.

    Args:
        summary_path: The summary to mark (an archived copy, or one that could
            not be moved).
        reason: Why it is out of date.
        current: Where the current figures come from (the tool call).
    """
    summary = _read_json(summary_path)
    if summary is None or summary.get("stale") is True:
        return
    note = (
        f"{_STALE_PREFIX} — superseded on {_now().isoformat(timespec='seconds')}: {reason}. "
        f"Do not answer from this file; {current}."
    )
    description = str(summary.get("description") or "")
    marked: dict[str, Any] = {"stale": True, "note": note, "stale_reason": reason}
    marked.update({k: v for k, v in summary.items() if k not in marked})
    marked["description"] = f"{_STALE_PREFIX}: {description}" if description else _STALE_PREFIX
    summary_path.write_text(json.dumps(marked, indent=1) + "\n", encoding="utf-8")


def _mark_confirmation_stale(record_path: Path, reason: str) -> None:
    """Take the roll-out marker off an archived confirmation so no core accepts it."""
    from medmcp_cohort.engine.review import CONFIRMATION_KIND, CONFIRMATION_MARKER

    record = _read_json(record_path)
    if record is None:
        return
    marked: dict[str, Any] = {
        "stale": True,
        "note": (
            f"{_STALE_PREFIX}: {reason}. This confirmation was archived and cannot be "
            "rolled out; select, review and confirm again."
        ),
        "archived_marker": {
            CONFIRMATION_MARKER: record.pop(CONFIRMATION_MARKER, None),
            "kind": record.get("kind"),
        },
    }
    if record.get("kind") == CONFIRMATION_KIND:
        record["kind"] = f"{CONFIRMATION_KIND} (archived, superseded)"
    marked.update(record)
    record_path.write_text(json.dumps(marked, indent=1, default=str) + "\n", encoding="utf-8")


def archive_files(
    index_dir: Path,
    files: Iterable[Path],
    *,
    label: str,
    reason: str,
    current: str,
    folder: Path | None = None,
    changed: Iterable[Path] = (),
) -> Archived | None:
    """Move *files* into an archive folder below *index_dir* and say why there.

    Only files this stack provably wrote are moved (and marked); the others stay
    where they are, byte for byte, and are named in :attr:`Archived.left`.

    Args:
        index_dir: The index folder (the archive goes into its ``archive/``).
        files: The files to move (missing ones are skipped).
        label: Short name of the archive folder (``stale-index``,
            ``replaced-<name>``).
        reason: Why they are out of date (written to ``ARCHIVED.txt``).
        current: What to call instead.
        folder: An archive folder made earlier in the same call, to add to.
        changed: Files the stack wrote that were changed since and that the
            caller is about to write over: moved as they are (never marked), so
            the changes survive.

    Returns:
        What was moved and left, or None when there was neither.

    Raises:
        OSError: When the files cannot be moved.
    """
    todo, left = split_own(files)
    as_is = [path for path in dict.fromkeys(changed) if path.is_file() and path not in todo]
    left = [path for path in left if path not in as_is]
    if not todo and not as_is:
        return Archived(None, [], [path.name for path in left]) if left else None
    target = folder or new_archive_dir(index_dir, label)
    moved: list[str] = []
    for path in [*todo, *as_is]:
        destination = target / path.name
        shutil.move(str(path), str(destination))
        forget(path)
        moved.append(path.name)
        if path in as_is:
            continue
        if path.name == SUMMARY_FILENAME:
            mark_summary_stale(destination, reason, current)
        elif path.name.endswith("_confirmed.json"):
            _mark_confirmation_stale(destination, reason)
    readme = target / ARCHIVE_README
    previous = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    readme.write_text(
        previous + f"{_STALE_PREFIX}. Moved here on {_now().isoformat(timespec='seconds')} because "
        f"{reason}.\nDo not read these files or report them as current results; {current}.\n"
        f"Files: {', '.join(moved)}\n"
        + (
            f"Changed after medmcp-cohort wrote them, moved here as they are: "
            f"{', '.join(path.name for path in as_is)}\n"
            if as_is
            else ""
        )
        + "\n",
        encoding="utf-8",
    )
    return Archived(target, moved, [path.name for path in left], [path.name for path in as_is])


def archive_superseded_selections(
    index_dir: Path,
    index_csv: Path,
    current_sha: str | None,
    *,
    reason: str,
    current: str,
    folder: Path | None = None,
) -> Archived | None:
    """Archive every selection family in *index_dir* not made against *current_sha*."""
    families = superseded_selections(index_dir, index_csv, current_sha)
    files = [path for paths in families.values() for path in paths]
    return archive_files(
        index_dir, files, label="stale-selections", reason=reason, current=current, folder=folder
    )


def archive_previous(
    folder: Path,
    stem: str,
    suffixes: Iterable[str],
    *,
    writes: Iterable[str],
    what: str,
    current: str,
) -> str:
    """Archive the earlier files of *stem* before a tool writes that name again.

    Files this stack did not write (or that were changed since) are left in
    place; where the tool is about to write over one of them, the call is
    refused instead, before anything is moved or written.

    Args:
        folder: Where the tool writes.
        stem: The selection name.
        suffixes: The files the tool is about to write, plus those derived from
            them (a new manifest supersedes its review and confirmation).
        writes: The suffixes of the files the tool is about to write.
        what: How to name them (``selection 'tof'``).
        current: What the new files are, for ``ARCHIVED.txt``.

    Returns:
        A sentence for the user, or ``""`` when there was nothing earlier.

    Raises:
        FileExistsError: When a file the stack did not write is where the tool
            is about to write.
    """
    files = selection_family(folder, stem, suffixes)
    if not files:
        return ""
    targets = {f"{stem}{suffix}" for suffix in writes}
    _, other = split_own(files)
    in_the_way = [path for path in other if path.name in targets]
    changed = [path for path in in_the_way if was_written(path)]
    foreign = [path for path in in_the_way if path not in changed]
    if foreign:
        raise FileExistsError(
            f"{', '.join(str(path) for path in foreign)}: not written by this stack, and the "
            f"{what} would be written over it. Nothing was moved or written. Pass another "
            "name or output_dir, or ask the user to move that file."
        )
    created = ""
    for suffix in _RECORD_SUFFIXES:
        record = _read_json(folder / f"{stem}{suffix}")
        if record is not None:
            created = str(record.get("created") or record.get("confirmed_at") or "")
            break
    when = f" (from {created})" if created else ""
    archived = archive_files(
        folder,
        files,
        label=f"replaced-{stem}",
        reason=f"the {what} was written again; these are the earlier files{when}",
        current=current,
        changed=changed,
    )
    if archived is None:
        return ""
    parts = [
        (
            f"An earlier {what}{when} existed under the same name; its files "
            f"({', '.join(archived.files)}) were moved to {archived.folder} and replaced by "
            "this call's result. Report only this call's result."
            + (
                f" {', '.join(archived.changed)} had been changed after this stack wrote it; "
                "it was moved as it is, not overwritten."
                if archived.changed
                else ""
            )
        )
        if archived.files
        else "",
        left_in_place_note(archived.left),
    ]
    return " ".join(part for part in parts if part)


# --------------------------------------------------------------------------- #
# Writing (and rebuilding) an index
# --------------------------------------------------------------------------- #


@dataclass
class IndexWrite:
    """What :func:`write_index` wrote and moved away."""

    summary: dict[str, Any]
    index_path: Path
    index_sha256: str
    changed: bool
    archived: list[Archived] = field(default_factory=list)

    def archive_note(self) -> str:
        """A sentence naming what was archived and what was left in place, or ``""``."""
        moved = [item.sentence() for item in self.archived if item.files]
        parts = [
            (
                "Out-of-date files from the earlier index (summaries, checks, selections, "
                "reviews, confirmations made against it) were moved out of the way: "
                + "; ".join(moved)
                + ". They are not current; do not read or report them."
            )
            if moved
            else "",
            left_in_place_note(name for item in self.archived for name in item.left),
        ]
        return " ".join(part for part in parts if part)


def summarize_call(index_dir: Path, dataset_dir: Path) -> str:
    """The sentence pointing at the current figures of an index folder."""
    target = dataset_dir if index_dir == dataset_dir / INDEX_DIRNAME else index_dir / INDEX_FILENAME
    return f"call summarize_dataset(index_path='{target}') for the current figures"


def write_index(root: Path, out_dir: Path, *, reason: str = "") -> IndexWrite:
    """Index *root* into *out_dir*; archive what the previous index there superseded.

    When an index already exists in *out_dir* and the new rows differ from it,
    the old index, its summary and side files and everything the query tools
    computed from it go to ``archive/<time>_stale-index/`` first. Afterwards
    every selection family whose record names another version of the index is
    archived too. An unchanged index keeps its derived files and selections.

    Args:
        root: The dataset folder (resolved).
        out_dir: The index folder (exists, writable).
        reason: Why the index is rebuilt (for ``ARCHIVED.txt``); empty for a
            plain ``index_dataset`` call.

    Returns:
        An :class:`IndexWrite`.
    """
    import pandas as pd

    from medmcp_cohort.engine.dataset_index import build_series_index, summarise_index

    build = build_series_index(root)
    index_path = out_dir / INDEX_FILENAME
    data = build.frame.to_csv(index=False, lineterminator="\n")
    new_sha = sha256_bytes(data.encode("utf-8"))
    old_sha = sha256_path(index_path)
    current = summarize_call(out_dir, root)
    why = reason or "the dataset was indexed again"
    archived: list[Archived] = []
    changed = old_sha is not None and old_sha != new_sha
    if changed:
        # Files of the stack's changed since, about to be written again: moved as they
        # are rather than overwritten.
        rewritten = [index_path, out_dir / SUMMARY_FILENAME]
        rewritten += [out_dir / PROBLEMS_FILENAME] if build.problems else []
        rewritten += [out_dir / TABLES_FILENAME] if build.tables else []
        rewritten += [out_dir / name for name in build.key_values]
        moved = archive_files(
            out_dir,
            index_files(out_dir) + derived_files(out_dir),
            label="stale-index",
            reason=f"{why} and the new index differs from this one",
            current=current,
            changed=[path for path in rewritten if was_written(path) and not is_own(path)],
        )
        if moved is not None:
            # Unrecorded files at these names (an index of an earlier stack version) are
            # written over, as on every re-index; they are not "left in place".
            moved.left = [name for name in moved.left if out_dir / name not in rewritten]
        if moved is not None:
            archived.append(moved)
    else:
        # Same rows: only side files of tables that are gone are out of date.
        wanted = set(build.key_values)
        own, other = split_own(
            path for path in _globbed(out_dir, INDEX_SIDE_PATTERNS) if path.name not in wanted
        )
        for stale in own:
            stale.unlink()
        forget(*own)
        if other:
            archived.append(Archived(None, [], [path.name for path in other]))
    index_path.write_text(data, encoding="utf-8", newline="")
    summary = summarise_index(build, root, index_path.resolve())
    problems_path = out_dir / PROBLEMS_FILENAME
    if build.problems:
        pd.DataFrame(
            [
                {"kind": item.kind, "path": item.path, "detail": item.detail}
                for item in build.problems
            ]
        ).to_csv(problems_path, index=False)
    elif is_own(problems_path):
        problems_path.unlink()  # problems of an earlier index must not outlive it
        forget(problems_path)
    for csv_name, records in build.key_values.items():
        # Per-subject key-value files (ACDC Info.cfg) as one table next to the index.
        pd.DataFrame(records).to_csv(out_dir / csv_name, index=False)
    tables_path = out_dir / TABLES_FILENAME
    if build.tables:
        pd.DataFrame([table.as_record() for table in build.tables]).to_csv(tables_path, index=False)
    elif is_own(tables_path):
        tables_path.unlink()  # a stale inventory must not outlive a re-index
        forget(tables_path)
    summary["tables_path"] = str(tables_path.resolve()) if build.tables else None
    summary_path = out_dir / SUMMARY_FILENAME
    summary["summary_path"] = str(summary_path.resolve())
    summary["problems_path"] = str(problems_path.resolve()) if build.problems else None
    summary_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    record_written(
        index_path,
        summary_path,
        *([problems_path] if build.problems else []),
        *([tables_path] if build.tables else []),
        *(out_dir / csv_name for csv_name in build.key_values),
    )
    selections = archive_superseded_selections(
        out_dir,
        index_path,
        new_sha,
        reason=f"{why}; these selections were made against an earlier version of the index",
        current="select the series again with select_series on the current index",
        folder=archived[0].folder if archived else None,
    )
    if selections is not None and not archived:
        archived.append(selections)
    elif selections is not None:
        archived[0].merge(selections)
    return IndexWrite(summary, index_path, new_sha, changed, archived)


@dataclass
class Refresh:
    """A stale index that was rebuilt in a query call."""

    index_csv: Path
    reason: str
    n_files: int
    seconds: float
    write: IndexWrite

    @property
    def notice(self) -> str:
        """What to tell the user before the answer."""
        text = (
            f"The index was out of date ({self.reason}) and was rebuilt in this call "
            f"({self.n_files} files, {self.seconds:.0f} s); the figures below come from the "
            "rebuilt index."
        )
        parts = [text, self.write.archive_note(), kept_selections_note(self.index_csv)]
        return " ".join(part for part in parts if part)


@dataclass
class Unchecked:
    """An index whose folder was too large to compare with it in this call."""

    index_csv: Path
    reason: str
    call: str

    @property
    def notice(self) -> str:
        """What to tell the user before the answer."""
        return (
            f"The index was not checked against its folder ({self.reason}), so it may be "
            "out of date: files added, removed or changed since it was indexed are not in "
            f"it. Tell the user and offer to re-index with {self.call} (it reads every file "
            "header, which takes a while); the answer below comes from the index as it was "
            "written."
        )


def kept_selections_note(index_csv: Path) -> str:
    """Name the selections next to *index_csv* that still match it, as earlier results.

    A rebuilt index with the same rows keeps the selections made against it; they
    are still valid, but they answer an earlier question (rehearsal U5 reported an
    old confirmation as the current result).
    """
    folder = index_csv.parent
    current = sha256_path(index_csv)
    kept: list[str] = []
    for criteria in sorted(folder.glob("*_criteria.json")):
        record = _read_json(criteria) or {}
        path, digest = _recorded_index(record)
        if digest != current or (path and not _same_file(path, index_csv)):
            continue
        stem = criteria.name.removesuffix("_criteria.json")
        state = (
            "confirmed"
            if (folder / f"{stem}_confirmed.csv").is_file()
            else (
                "reviewed, draft" if (folder / f"{stem}_review_DRAFT.csv").is_file() else "selected"
            )
        )
        created = str(record.get("created") or "")
        kept.append(f"'{stem}' ({state}{', ' + created if created else ''})")
    if not kept:
        return ""
    return (
        "Selections from earlier calls still match the rebuilt index and were kept: "
        + ", ".join(kept)
        + ". They are earlier results: answer the current question with a new "
        "select_series call, not from those files."
    )


def _target(index_csv: Path) -> tuple[Path | None, str]:
    """The dataset folder of an index and the ``index_dataset`` call that rebuilds it."""
    summary = _read_json(index_csv.with_name(SUMMARY_FILENAME)) or {}
    recorded = str(summary.get("dataset_dir") or "")
    dataset_dir = Path(recorded) if recorded else None
    if index_csv.parent.name == INDEX_DIRNAME and index_csv.parent.parent.is_dir():
        # <dataset>/.medmcp/ belongs to <dataset>, also when the folder was moved or
        # copied since (the recorded path then names the old place).
        dataset_dir = index_csv.parent.parent
    shown = dataset_dir if dataset_dir is not None else index_csv.parent
    default_dir = shown / INDEX_DIRNAME
    output = "" if index_csv.parent == default_dir else f", output_dir='{index_csv.parent}'"
    return dataset_dir, f"index_dataset(dataset_dir='{shown}'{output})"


def refresh_if_stale(index_csv: Path) -> Refresh | Unchecked | None:
    """Rebuild a stale index in place when affordable; otherwise archive it and refuse.

    Args:
        index_csv: The resolved ``series_index.csv``. Other tables (a manifest,
            a hand-made index without summary) are never touched.

    Returns:
        None when the index is current; a :class:`Refresh` when it was rebuilt;
        an :class:`Unchecked` (with a notice for the user) when its folder was
        too large to check.

    Raises:
        StaleIndexError: When it is stale and too large (or its folder is gone):
            the old index and everything computed from it were archived first,
            and the message names the ``index_dataset`` call.
    """
    from medmcp_cohort.engine.dataset_query import StaleIndexError

    if index_csv.name != INDEX_FILENAME:
        return None
    status = index_status(index_csv, SUMMARY_FILENAME, INDEX_SCHEMA_VERSION)
    if status.state == NOT_CHECKED:
        return Unchecked(index_csv, status.reason, _target(index_csv)[1])
    if status.state != STALE:
        return None
    reason = status.reason
    index_dir = index_csv.parent
    dataset_dir, call = _target(index_csv)
    limit = auto_reindex_limit()
    fingerprint = None
    if dataset_dir is not None and dataset_dir.is_dir():
        skip = index_dir if index_dir.resolve().is_relative_to(dataset_dir.resolve()) else None
        fingerprint = folder_fingerprint(dataset_dir, skip=skip, budget_s=FINGERPRINT_BUDGET_S)
    if dataset_dir is not None and fingerprint is not None and fingerprint["n_files"] <= limit:
        start = time.monotonic()
        try:
            write = write_index(
                dataset_dir.resolve(), index_dir, reason=f"the index was stale: {reason}"
            )
        except OSError:
            write = None
        if write is not None:
            return Refresh(
                index_csv, reason, int(fingerprint["n_files"]), time.monotonic() - start, write
            )
        why = f"rebuilding it into {index_dir} failed (not writable?)"
    elif dataset_dir is None or not dataset_dir.is_dir():
        why = f"its dataset folder {dataset_dir or '(not recorded)'} is not there"
    elif fingerprint is None:
        why = f"counting the files of {dataset_dir} took longer than {FINGERPRINT_BUDGET_S:.0f} s"
    else:
        why = (
            f"the folder holds {fingerprint['n_files']} files, more than the {limit} rebuilt "
            "automatically"
        )
    current = f"call {call} first"
    archived_note = ""
    try:
        files = index_files(index_dir) + derived_files(index_dir)
        moved = archive_files(
            index_dir,
            files,
            label="stale-index",
            reason=f"the index was stale: {reason}",
            current=current,
        )
        selections = archive_superseded_selections(
            index_dir,
            index_csv,
            None,
            reason=f"the index these selections were made against was stale: {reason}",
            current=current,
            folder=moved.folder if moved is not None else None,
        )
        done = [item for item in (moved, selections) if item is not None]
        folder = next((item.folder for item in done if item.folder is not None), None)
        if folder is not None:
            archived_note = (
                f" The old index and every result made from it (summary, checks, selections, "
                f"reviews, confirmations) were moved to {folder} so they cannot be read as "
                "current; do not read them."
            )
        left = left_in_place_note(name for item in done for name in item.left)
        archived_note += f" {left}" if left else ""
    except OSError:
        summary_path = index_csv.with_name(SUMMARY_FILENAME)
        if is_own(summary_path):
            with contextlib.suppress(OSError):
                mark_summary_stale(summary_path, reason, current)
                record_written(summary_path)
    raise StaleIndexError(
        f"the index {index_csv} is stale: {reason}. It was not rebuilt automatically because "
        f"{why}.{archived_note} Nothing was computed. Call {call} (it reads every file "
        "header, which takes a while), then repeat this call with the new index_path. Say so "
        "to the user instead of answering from old files."
    )


def _manifest_index(path: Path) -> tuple[str, str, str] | None:
    """``(kind, index path, index sha256)`` for a selection or confirmed manifest.

    A ``<name>_series.csv`` from ``select_series`` records its index in
    ``<name>_criteria.json``; a ``<name>_confirmed.csv`` in
    ``<name>_confirmed.json``. Any other file gives None.
    """
    name = path.name
    if name.endswith("_confirmed.csv"):
        record = _read_json(path.with_name(name.removesuffix(".csv") + ".json")) or {}
        index = cast("dict[str, Any]", record.get("index") or {})
        kind, where, digest = "confirmed selection", index.get("path"), index.get("sha256")
    elif name.endswith("_series.csv"):
        record = _read_json(path.with_name(name.removesuffix("_series.csv") + "_criteria.json"))
        record = record or {}
        kind, where, digest = "selection", record.get("index_path"), record.get("index_sha256")
    else:
        return None
    if not where:
        return None
    return kind, str(where), str(digest or "")


def check_manifest_index(paths: Iterable[Path | str | None], *, what: str) -> str:
    """Refuse a selection or confirmed manifest made from an index that is out of date.

    Args:
        paths: The inputs of a tool call; only selection (``_series.csv``) and
            confirmed (``_confirmed.csv``) manifests are checked.
        what: The tool, for the message.

    Returns:
        A notice for the user when the index could not be checked (its folder
        is too large), else ``""``.

    Raises:
        StaleIndexError: The index the manifest was made from is gone, was
            rewritten since, or no longer matches its folder or these rules.
    """
    from medmcp_cohort.engine.dataset_query import StaleIndexError

    notices: list[str] = []
    for item in paths:
        if item is None or not str(item).strip():
            continue
        path = Path(item)
        found = _manifest_index(path) if path.is_file() else None
        if found is None:
            continue
        kind, where, digest = found
        index_csv = Path(where)
        again = (
            "Re-index the dataset if needed, select again with select_series, review and "
            "confirm, then repeat this call with the new manifest. Say so to the user."
        )
        if not index_csv.is_file():
            raise StaleIndexError(
                f"{what}: the {kind} {path} was made from the index {index_csv}, which is no "
                f"longer there (archived as stale, or moved). Nothing was computed. {again}"
            )
        if digest and sha256_path(index_csv) != digest:
            raise StaleIndexError(
                f"{what}: the {kind} {path} was made from an earlier version of the index "
                f"{index_csv}. Nothing was computed. {again}"
            )
        status = index_status(index_csv, SUMMARY_FILENAME, INDEX_SCHEMA_VERSION)
        if status.state == STALE:
            raise StaleIndexError(
                f"{what}: the {kind} {path} was made from the index {index_csv}, which is "
                f"stale: {status.reason}. Nothing was computed. {again}"
            )
        if status.state == NOT_CHECKED:
            notices.append(Unchecked(index_csv, status.reason, _target(index_csv)[1]).notice)
    return " ".join(dict.fromkeys(notices))
