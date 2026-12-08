"""Tell whether a series index still describes its folder and this stack's rules.

A rehearsal answered "3,774 subjects" for LUMIERE (91 patients) because the
summary was computed from an index an older version of the indexer had written
into the dataset's ``.medmcp`` folder. Every index therefore records two cheap
fingerprints in ``dataset_summary.json``:

- ``engine``: a hash of the source code that decides what an index row says
  (classification, layout, geometry, header readers). Another hash means the
  index was written by other rules.
- ``fingerprint``: the number of files below the dataset folder, the newest
  modification time among them, and a digest of every file's relative path,
  size and modification time (dot folders such as ``.medmcp``, the index's own
  folder and what MedMCP tools wrote beside their sources are skipped). A file
  added, removed, renamed or rewritten changes it, also one restored with an
  older time (``cp -p``, a backup).

:func:`index_status` compares both with the current stack and folder. A folder
too large to walk within :data:`FINGERPRINT_BUDGET_S` is ``not_checked``, never
silently current.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Final, cast

from medmcp_cohort.engine.derivatives import derived_names

#: Modules whose code decides the content of an index row.
_ENGINE_MODULES: Final = (
    "dataset_index",
    "derivatives",
    "geometry",
    "laterality",
    "layout",
    "series_rules",
    "table_inventory",
    "volume_header",
)
#: The fingerprint walk stops (and the content check is skipped) after this long.
FINGERPRINT_BUDGET_S: Final = 10.0
#: File systems round modification times; differences below this are equal.
_MTIME_TOLERANCE_S: Final = 1e-3
#: Version of the fingerprint layout. Version 1 (no ``version`` key) has no
#: digest; such an index is compared on its count, newest time and, where it has
#: one, the hash of the file names (``names``, v0.3.0).
FINGERPRINT_VERSION: Final = 2
#: The digest is a sum of per-file hashes modulo this, so the walk order is irrelevant.
_DIGEST_MODULUS: Final = 1 << 64
#: Freshness states of an index.
CURRENT: Final = "current"
STALE: Final = "stale"
NOT_CHECKED: Final = "not_checked"


#: A walk that ran out of time is not repeated for this long: one tool call
#: checks the index more than once, and each would cost the full budget again.
_NOT_CHECKED_REUSE_S: Final = 60.0


@dataclass(frozen=True)
class IndexStatus:
    """Whether an index still describes its folder.

    Attributes:
        state: :data:`CURRENT`, :data:`STALE` or :data:`NOT_CHECKED` (the folder
            is too large to check within the time budget).
        reason: For ``stale``, what changed; for ``not_checked``, why it was not
            checked; empty when current.
    """

    state: str
    reason: str = ""


@cache
def engine_id() -> str:
    """A short hash of the indexing code; changes whenever a rule changes."""
    digest = hashlib.sha256()
    folder = Path(__file__).parent
    for name in _ENGINE_MODULES:
        digest.update(name.encode())
        digest.update((folder / f"{name}.py").read_bytes())
    return digest.hexdigest()[:16]


def folder_fingerprint(
    root: Path, *, skip: Path | None = None, budget_s: float | None = None
) -> dict[str, Any] | None:
    """Count the files below *root*, find the newest modification time, digest them.

    Only files count: a folder's own modification time changes whenever a file
    is written into it (a mask beside a scan), which is not a change to the
    data; a renamed, resized or rewritten file changes the digest instead.

    Entries whose name starts with a dot are skipped (``.medmcp``, ``.git``),
    as is *skip* (an index written into a sub-folder of the dataset), and what
    MedMCP tools wrote beside their sources (:mod:`.derivatives`), so that a
    mask written next to a scan does not make the index out of date.

    Args:
        root: The indexed folder.
        skip: A folder below *root* not to look into.
        budget_s: Give up after this many seconds and return None.

    Returns:
        ``{"version", "n_files", "newest_mtime", "digest", "names"}``, or None
        when the folder is missing or the budget ran out. ``digest`` sums a hash
        of (relative path, size, modification time in ns) over the files;
        ``names`` hashes their relative paths (kept to compare indexes v0.3.0
        recorded).
    """
    if not root.is_dir():
        return None
    start = time.monotonic()
    skipped = None if skip is None else os.path.realpath(skip)
    n_files, newest, digest = 0, 0.0, 0
    names: list[str] = []
    base = str(root)
    stack = [base]
    while stack:
        if budget_s is not None and time.monotonic() - start > budget_s:
            return None
        folder = stack.pop()
        try:
            with os.scandir(folder) as scan:
                entries = list(scan)
            derived = derived_names(Path(folder), [entry.name for entry in entries])
            for entry in entries:
                if entry.name.startswith(".") or entry.name in derived:
                    continue
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                    if is_dir and skipped is not None and os.path.realpath(entry.path) == skipped:
                        continue
                    stat = None if is_dir else entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat is None:
                    stack.append(entry.path)
                else:
                    n_files += 1
                    newest = max(newest, stat.st_mtime)
                    digest = (digest + _file_hash(base, entry.path, stat)) % _DIGEST_MODULUS
                    names.append(os.path.relpath(entry.path, base))
        except OSError:
            continue
    return {
        "version": FINGERPRINT_VERSION,
        "n_files": n_files,
        "newest_mtime": newest,
        "digest": f"{digest:016x}",
        "names": _names_hash(names),
    }


def _names_hash(names: list[str]) -> str:
    """The hash of the sorted relative file names, as v0.3.0 recorded it."""
    text = "\n".join(sorted(names)).encode("utf-8", "surrogateescape")
    return hashlib.sha256(text).hexdigest()[:16]


def _file_hash(base: str, path: str, stat: os.stat_result) -> int:
    """A 64-bit hash of a file's relative path, size and modification time."""
    text = f"{os.path.relpath(path, base)}\0{stat.st_size}\0{stat.st_mtime_ns}"
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def index_fingerprint(root: Path, index_dir: Path) -> dict[str, Any] | None:
    """The fingerprint of *root* as recorded with an index written to *index_dir*."""
    skip = index_dir if _inside(index_dir, root) else None
    return folder_fingerprint(root, skip=skip)


_NOT_CHECKED_RECENTLY: dict[tuple[str, int], tuple[float, IndexStatus]] = {}


def index_staleness(index_csv: Path, summary_name: str, schema_version: int) -> str:
    """Why the index at *index_csv* is out of date, or empty when it is not known to be.

    The ``stale`` reason of :func:`index_status`; an index that could not be
    checked gives ``""`` here, so callers that only refuse stale indexes use this
    and callers that tell the user use :func:`index_status`.
    """
    status = index_status(index_csv, summary_name, schema_version)
    return status.reason if status.state == STALE else ""


def index_status(index_csv: Path, summary_name: str, schema_version: int) -> IndexStatus:
    """Whether the index at *index_csv* still describes its folder and these rules.

    Args:
        index_csv: The ``series_index.csv``.
        summary_name: The summary file written next to it.
        schema_version: The current index schema version.

    Returns:
        An :class:`IndexStatus`. An index without a summary file next to it (a
        hand-made table) or without a recorded folder is ``current`` (nothing
        to compare); a folder too large to walk in :data:`FINGERPRINT_BUDGET_S`
        is ``not_checked``.
    """
    summary_path = index_csv.with_name(summary_name)
    if not summary_path.is_file():
        return IndexStatus(CURRENT)
    try:
        summary = cast("dict[str, Any]", json.loads(summary_path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return IndexStatus(STALE, f"its summary {summary_path.name} cannot be read")
    recorded_schema = summary.get("schema_version")
    if recorded_schema != schema_version:
        return IndexStatus(
            STALE,
            f"it was written with index schema {recorded_schema}, this stack writes schema "
            f"{schema_version}",
        )
    if summary.get("engine") != engine_id():
        return IndexStatus(
            STALE,
            "it was written by another version of the indexing rules (sequence, layout and "
            "session parsing may differ)",
        )
    recorded = cast("dict[str, Any] | None", summary.get("fingerprint"))
    dataset_dir = Path(str(summary.get("dataset_dir", "")))
    if not recorded or not str(summary.get("dataset_dir", "")) or not dataset_dir.is_dir():
        return IndexStatus(CURRENT)
    key = (str(index_csv.resolve()), summary_path.stat().st_mtime_ns)
    unchecked = _NOT_CHECKED_RECENTLY.get(key)
    if unchecked is not None and time.monotonic() - unchecked[0] < _NOT_CHECKED_REUSE_S:
        return unchecked[1]
    skip = index_csv.parent if _inside(index_csv.parent, dataset_dir) else None
    current = folder_fingerprint(dataset_dir, skip=skip, budget_s=FINGERPRINT_BUDGET_S)
    if current is None:
        status = IndexStatus(
            NOT_CHECKED,
            f"the folder {dataset_dir} is too large to check in {FINGERPRINT_BUDGET_S:.0f} s",
        )
        _NOT_CHECKED_RECENTLY[key] = (time.monotonic(), status)
        return status
    before, now = int(recorded.get("n_files", -1)), int(current["n_files"])
    if before != now:
        return IndexStatus(
            STALE, f"the folder held {before} files when it was indexed and holds {now} now"
        )
    if float(current["newest_mtime"]) > float(recorded.get("newest_mtime", 0)) + _MTIME_TOLERANCE_S:
        return IndexStatus(STALE, "files in the folder changed after it was indexed")
    # An index recorded before the digest (fingerprint version 1) is compared on
    # count, newest time and its name hash if it has one; the next index_dataset
    # adds the digest.
    if recorded.get("version") == FINGERPRINT_VERSION:
        if current["digest"] != recorded.get("digest"):
            return IndexStatus(
                STALE,
                "files in the folder were renamed, resized or rewritten (also with an older "
                "modification time) after it was indexed",
            )
    elif recorded.get("names", current["names"]) != current["names"]:
        return IndexStatus(STALE, "files in the folder were renamed or moved after it was indexed")
    return IndexStatus(CURRENT)
