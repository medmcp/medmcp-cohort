"""The ``notice`` a tool result carries when the stack moved or rebuilt files in that call."""

from __future__ import annotations

from typing import Any, Final, TypedDict

#: Keys a result leads with, in this order: harnesses and models cut long tool
#: outputs, and these must survive the cut.
LEADING_KEYS: Final = ("notice", "confirmed", "summary", "questions", "next_step", "_render")


class NoticeField(TypedDict, total=False):
    """Base of every result that may carry a ``notice`` (an optional key).

    Attributes:
        notice: Only when the stack rebuilt an out-of-date index or moved earlier
            results to an archive folder in this call: what to tell the user first.
            ``None`` otherwise. FastMCP turns an absent key into ``None`` when it
            validates the structured result, so the type must allow it.
    """

    notice: str | None


class SelectionState(NoticeField):
    """Base of the selection-flow results: whether anything is confirmed yet.

    Attributes:
        confirmed: True only in a ``confirm_selection`` result (which carries
            ``confirmed_path``); False everywhere else, so "confirmed" is never
            said after a selection, a count or a review.
    """

    confirmed: bool


def lead_with_key_fields(result: Any) -> None:
    """Move :data:`LEADING_KEYS` to the front of *result*, in place."""
    leading = {key: result[key] for key in LEADING_KEYS if key in result}
    rest = {key: value for key, value in result.items() if key not in leading}
    result.clear()
    result.update(leading)
    result.update(rest)


def announce(result: Any, notice: str) -> None:
    """Put *notice* into a tool result and make the model say it before the answer.

    Also puts the keys the answer depends on (:data:`LEADING_KEYS`) first, so a
    cut-off output still shows them.

    Args:
        result: A tool result with a ``_render`` key (and a ``notice`` key).
        notice: What happened (an index rebuilt, earlier files archived); empty
            leaves the content as it is.
    """
    if not notice:
        lead_with_key_fields(result)
        return
    previous = str(result.get("notice") or "")
    result["notice"] = f"{previous} {notice}".strip()
    result["_render"] = (
        f"SAY THIS FIRST, before the answer: {notice} Never read or quote files from an "
        "archive folder as current results.\n" + str(result.get("_render", ""))
    )
    lead_with_key_fields(result)
