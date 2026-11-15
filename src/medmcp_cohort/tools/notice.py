"""The ``notice`` a tool result carries when the stack moved or rebuilt files in that call."""

from __future__ import annotations

from typing import Any, TypedDict


class NoticeField(TypedDict, total=False):
    """Base of every result that may carry a ``notice`` (an optional key).

    Attributes:
        notice: Only when the stack rebuilt an out-of-date index or moved earlier
            results to an archive folder in this call: what to tell the user first.
            ``None`` otherwise. FastMCP turns an absent key into ``None`` when it
            validates the structured result, so the type must allow it.
    """

    notice: str | None


def announce(result: Any, notice: str) -> None:
    """Put *notice* into a tool result and make the model say it before the answer.

    Args:
        result: A tool result with a ``_render`` key (and a ``notice`` key).
        notice: What happened (an index rebuilt, earlier files archived); empty
            leaves the result as it is.
    """
    if not notice:
        return
    previous = str(result.get("notice") or "")
    result["notice"] = f"{previous} {notice}".strip()
    result["_render"] = (
        f"SAY THIS FIRST, before the answer: {notice} Never read or quote files from an "
        "archive folder as current results.\n" + str(result.get("_render", ""))
    )
