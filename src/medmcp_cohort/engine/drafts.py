"""Draft reviews are not selections: recognise them and refuse them.

``review_selection`` writes ``<name>_review_DRAFT.csv`` / ``.json`` / ``.html``.
They describe the candidates and what is still open; they are not a final
selection. The final list exists only after ``confirm_selection``
(``<name>_confirmed.csv`` with its confirmation record). Every tool that reads a
selection, a review or a table calls :func:`refuse_draft` on its inputs, so a
draft is never analysed, exported, planned or drawn as if it were confirmed.

No pandas here: the tools import this at call time and it must stay cheap.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Final

#: The files of a review, by kind; the names say DRAFT until confirmation.
DRAFT_SUFFIXES: Final[dict[str, str]] = {
    "csv": "_review_DRAFT.csv",
    "html": "_review_DRAFT.html",
    "json": "_review_DRAFT.json",
}
#: Review files of rule versions before 4 (they picked by quality rules silently).
LEGACY_REVIEW_SUFFIXES: Final[tuple[str, ...]] = ("_review.csv", "_review.html", "_review.json")
#: The ``kind`` of a review record.
REVIEW_KIND: Final = "medmcp-cohort review_selection"
#: The first CSV column of a review.
DRAFT_COLUMN: Final = "draft_status"


class DraftSelectionError(ValueError):
    """A draft review was given where a confirmed selection or a data table belongs."""


def draft_stem(path: Path) -> tuple[Path, str] | None:
    """``(folder, name)`` when *path* is a review_selection file, else None.

    Recognised by its name (``_review_DRAFT.*``, or a pre-v4 ``_review.*``), or by
    its content: a JSON record of kind ``review_selection``, a CSV whose first
    column is ``draft_status``.
    """
    name = path.name
    for suffix in (*DRAFT_SUFFIXES.values(), *LEGACY_REVIEW_SUFFIXES):
        if name.endswith(suffix):
            return path.parent, name.removesuffix(suffix)
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            head = handle.read(4096)
    except OSError:
        return None
    if path.suffix.lower() == ".json" and REVIEW_KIND in head:
        try:
            loaded: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(loaded, dict) and loaded.get("kind") == REVIEW_KIND:  # pyright: ignore[reportUnknownMemberType]
            return path.parent, path.stem
    first = head.lstrip("﻿").split("\n", 1)[0].split(",", 1)[0].strip().strip('"')
    if first == DRAFT_COLUMN:
        return path.parent, path.stem
    return None


def confirm_call(folder: Path, stem: str) -> str:
    """The ``confirm_selection`` call that turns the draft *stem* into the final list."""
    csv_path = (folder / f"{stem}{DRAFT_SUFFIXES['csv']}").resolve()
    return (
        f"confirm_selection(review_path='{csv_path}', user_reply=<the user's reply to the "
        "review, verbatim>, overrides=[...])"
    )


def refuse_draft(paths: Iterable[Path | str | None], *, what: str) -> None:
    """Raise :class:`DraftSelectionError` when any of *paths* is a draft review.

    Args:
        paths: The inputs of a tool call (files; folders and None are skipped).
        what: The tool, for the message.
    """
    for raw in paths:
        if raw is None or str(raw) == "":
            continue
        path = Path(str(raw))
        if path.is_dir():
            continue
        found = draft_stem(path)
        if found is None:
            continue
        folder, stem = found
        named = any(
            path.name.endswith(suffix)
            for suffix in (*DRAFT_SUFFIXES.values(), *LEGACY_REVIEW_SUFFIXES)
        )
        call = (
            confirm_call(folder, stem)
            if named
            else "confirm_selection(review_path=<the review's _review_DRAFT.csv>, "
            "user_reply=<the user's reply, verbatim>, overrides=[...])"
        )
        final = f"{stem}_confirmed.csv" if named else "<name>_confirmed.csv"
        raise DraftSelectionError(
            f"{path.name} is a DRAFT selection review, not a confirmed selection; {what} does "
            "not read drafts and nothing was done. After the user has answered the review, "
            f"call {call}; then use {final} (with its confirmation record) instead."
        )
