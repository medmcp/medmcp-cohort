"""Tell whether a series index still describes its folder and this stack's rules.

A rehearsal answered "3,774 subjects" for LUMIERE (91 patients) because the
summary was computed from an index an older version of the indexer had written
into the dataset's ``.medmcp`` folder. Every index therefore records two cheap
fingerprints in ``dataset_summary.json``:

- ``engine``: a hash of the source code that decides what an index row says
  (classification, layout, geometry, header readers). Another hash means the
  index was written by other rules.
- ``fingerprint``: the number of files below the dataset folder, the newest
  modification time among them and a hash of their names (dot folders such as
  ``.medmcp``, the index's own folder and what MedMCP tools wrote beside their
  sources are skipped). A file added, removed, renamed or rewritten changes it.

:func:`index_staleness` compares both with the current stack and folder.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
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
    """Count the files below *root*, find the newest modification time, hash their names.

    Only files count: a folder's own modification time changes whenever a file
    is written into it (a mask beside a scan), which is not a change to the
    data; a renamed or moved file changes the hash of the names instead.

    Entries whose name starts with a dot are skipped (``.medmcp``, ``.git``),
    as is *skip* (an index written into a sub-folder of the dataset), and what
    MedMCP tools wrote beside their sources (:mod:`.derivatives`), so that a
    mask written next to a scan does not make the index out of date.

    Args:
        root: The indexed folder.
        skip: A folder below *root* not to look into.
        budget_s: Give up after this many seconds and return None.

    Returns:
        ``{"n_files", "newest_mtime", "names"}``, or None when the folder is missing or
        the budget ran out.
    """
    if not root.is_dir():
        return None
    start = time.monotonic()
    skipped = None if skip is None else os.path.realpath(skip)
    n_files, newest = 0, 0.0
    names: list[str] = []
    stack = [str(root)]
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
                    if not is_dir:
                        newest = max(newest, entry.stat(follow_symlinks=False).st_mtime)
                except OSError:
                    continue
                if is_dir:
                    stack.append(entry.path)
                else:
                    n_files += 1
                    names.append(os.path.relpath(entry.path, root))
        except OSError:
            continue
    digest = hashlib.sha256("\n".join(sorted(names)).encode("utf-8", "surrogateescape"))
    return {"n_files": n_files, "newest_mtime": newest, "names": digest.hexdigest()[:16]}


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


def index_staleness(index_csv: Path, summary_name: str, schema_version: int) -> str:
    """Why the index at *index_csv* is out of date, or empty when it is current.

    Args:
        index_csv: The ``series_index.csv``.
        summary_name: The summary file written next to it.
        schema_version: The current index schema version.

    Returns:
        A sentence naming what changed, or ``""``. An index without a summary
        file next to it (a hand-made table) is not checked.
    """
    summary_path = index_csv.with_name(summary_name)
    if not summary_path.is_file():
        return ""
    try:
        summary = cast("dict[str, Any]", json.loads(summary_path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return f"its summary {summary_path.name} cannot be read"
    recorded_schema = summary.get("schema_version")
    if recorded_schema != schema_version:
        return (
            f"it was written with index schema {recorded_schema}, this stack writes schema "
            f"{schema_version}"
        )
    if summary.get("engine") != engine_id():
        return (
            "it was written by another version of the indexing rules (sequence, layout and "
            "session parsing may differ)"
        )
    recorded = cast("dict[str, Any] | None", summary.get("fingerprint"))
    dataset_dir = Path(str(summary.get("dataset_dir", "")))
    if not recorded or not str(summary.get("dataset_dir", "")) or not dataset_dir.is_dir():
        return ""
    skip = index_csv.parent if _inside(index_csv.parent, dataset_dir) else None
    current = folder_fingerprint(dataset_dir, skip=skip, budget_s=FINGERPRINT_BUDGET_S)
    if current is None:
        return ""
    before, now = int(recorded.get("n_files", -1)), int(current["n_files"])
    if before != now:
        return f"the folder held {before} files when it was indexed and holds {now} now"
    if float(current["newest_mtime"]) > float(recorded.get("newest_mtime", 0)) + _MTIME_TOLERANCE_S:
        return "files in the folder changed after it was indexed"
    if recorded.get("names", current["names"]) != current["names"]:
        return "files in the folder were renamed or moved after it was indexed"
    return ""
