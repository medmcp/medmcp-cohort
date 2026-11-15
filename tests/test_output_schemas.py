"""Every tool's output schema must accept what FastMCP serialises.

FastMCP turns a key a result leaves out into ``None`` (the field's default) when
it validates the structured result. A field declared ``str`` with default
``None`` therefore fails every call with "Output validation error: None is not
of type 'string'" -- which broke all index-reading tools once (``notice``).
"""

from __future__ import annotations

import asyncio
from typing import Any

from medmcp_cohort.server import mcp


def _allows_null(schema: dict[str, Any]) -> bool:
    if schema.get("type") == "null" or (
        isinstance(schema.get("type"), list) and "null" in schema["type"]
    ):
        return True
    return any(_allows_null(s) for s in schema.get("anyOf", []) + schema.get("oneOf", []))


def test_fields_defaulting_to_none_allow_null() -> None:
    """A property whose default is None must allow null in the output schema."""
    tools = asyncio.run(mcp.list_tools())
    bad: list[str] = []
    for tool in tools:
        schema = tool.outputSchema or {}
        for name, prop in (schema.get("properties") or {}).items():
            if "default" in prop and prop["default"] is None and not _allows_null(prop):
                bad.append(f"{tool.name}.{name}")
    assert not bad, f"fields default to None but do not allow null: {bad}"
