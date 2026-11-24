"""Record the files this stack writes, so it only ever moves, deletes or edits its own.

The dataset tools tidy up after themselves: a re-index archives the old index and
everything computed from it, a selection written again archives the earlier one, a
side file of a table that is gone is deleted. They find those files by name
(``groups_by_*.csv``, ``key_values_*.csv``, ``<name>_criteria.json`` ...) in a
folder the caller chose, where a file of the user's can carry the same name.

So every file a tool writes is recorded in ``<folder>/.medmcp-cohort/written.json``
with its size and SHA-256, and a tidy-up touches a file only when it is recorded
there and its content is still what the stack wrote. Anything else (a file of the
user's, one written before this record existed, or one of the stack's that was
changed since) is left where it is, byte for byte.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final, cast

#: Hidden sub-folder of an output folder that holds the record (hidden folders are
#: skipped by the dataset walk and the freshness fingerprint).
RECORD_DIRNAME: Final = ".medmcp-cohort"
RECORD_FILENAME: Final = "written.json"

_LOCK = threading.Lock()


def record_path(folder: Path) -> Path:
    """The record of the files this stack wrote into *folder*."""
    return folder / RECORD_DIRNAME / RECORD_FILENAME


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(folder: Path) -> dict[str, dict[str, Any]]:
    try:
        loaded: object = json.loads(record_path(folder).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    files = cast("dict[str, Any]", loaded).get("files")
    if not isinstance(files, dict):
        return {}
    return {
        str(name): cast("dict[str, Any]", entry)
        for name, entry in cast("dict[str, Any]", files).items()
        if isinstance(entry, dict)
    }


def _save(folder: Path, files: dict[str, dict[str, Any]]) -> None:
    target = record_path(folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "about": (
            "Files medmcp-cohort wrote into this folder (size and SHA-256 as written). "
            "It moves, deletes or edits only files listed here whose content is unchanged."
        ),
        "files": dict(sorted(files.items())),
    }
    handle, tmp = tempfile.mkstemp(dir=target.parent, prefix=".written-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(body, indent=1) + "\n")
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _by_folder(paths: Iterable[Path]) -> dict[Path, list[Path]]:
    grouped: dict[Path, list[Path]] = {}
    for path in paths:
        grouped.setdefault(path.parent, []).append(path)
    return grouped


def record_written(*paths: Path) -> None:
    """Record *paths* as written by this stack, with their current size and SHA-256.

    Call it right after writing. Best effort: when the record cannot be written,
    the files are simply not provably the stack's, and no tidy-up will touch them.

    Args:
        paths: Files this stack has just written (missing ones are skipped).
    """
    with _LOCK:
        for folder, written in _by_folder(paths).items():
            with contextlib.suppress(OSError):
                files = _load(folder)
                for path in written:
                    if path.is_file() and not path.is_symlink():
                        files[path.name] = {"size": path.stat().st_size, "sha256": _sha256(path)}
                _save(folder, files)


def forget(*paths: Path) -> None:
    """Drop *paths* from the record after the stack moved or deleted them."""
    with _LOCK:
        for folder, gone in _by_folder(paths).items():
            with contextlib.suppress(OSError):
                files = _load(folder)
                if any(path.name in files for path in gone):
                    for path in gone:
                        files.pop(path.name, None)
                    _save(folder, files)


def is_own(path: Path) -> bool:
    """True when this stack wrote *path* and its content is still what it wrote.

    A file the user changed afterwards counts as the user's: it may hold their
    work, and a tidy-up must not move, delete or rewrite it.
    """
    if not path.is_file() or path.is_symlink():
        return False
    entry = _load(path.parent).get(path.name)
    if entry is None:
        return False
    try:
        return entry.get("size") == path.stat().st_size and entry.get("sha256") == _sha256(path)
    except OSError:
        return False


def was_written(path: Path) -> bool:
    """True when this stack once wrote a file at *path* (its content may have changed since)."""
    return path.name in _load(path.parent)


def split_own(paths: Iterable[Path]) -> tuple[list[Path], list[Path]]:
    """``(own, not own)``: the existing *paths* this stack provably wrote, and the rest."""
    own: list[Path] = []
    other: list[Path] = []
    for path in dict.fromkeys(paths):
        if path.is_file():
            (own if is_own(path) else other).append(path)
    return own, other


def left_in_place_note(names: Iterable[str]) -> str:
    """The sentence naming files a tidy-up left alone, or ``""``."""
    listed = list(dict.fromkeys(names))
    if not listed:
        return ""
    return (
        f"{len(listed)} file(s) named like this stack's results were left in place, not "
        f"written by this stack (or changed since it wrote them): {', '.join(listed)}. They "
        "may be out of date; do not report them as current results."
    )
