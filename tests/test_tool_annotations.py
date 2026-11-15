"""Every tool declares the standard MCP hints, and the label names the user-reply tools.

A client that knows no stack or tool names (the MedMCP core in plan-first mode)
treats a tool by its ``ToolAnnotations`` as listed over MCP and by the
``requires_user_reply`` list in the image label. These tests list the tools
through a real MCP client session (in memory) so they see exactly what the core
sees, and pin each value; ``server.py`` says why each one is what it is.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import Tool

from medmcp_cohort.server import mcp

ROOT = Path(__file__).resolve().parents[1]

# (destructiveHint, idempotentHint); readOnlyHint is False and openWorldHint is
# False for every tool.
EXPECTED: dict[str, tuple[bool, bool]] = {
    "index_dataset": (True, True),
    "summarize_dataset": (True, True),
    "select_series": (False, False),
    "query_index": (True, True),
    "review_selection": (False, False),
    "confirm_selection": (False, False),
    "check_dataset": (True, True),
    "identify_body_regions": (True, True),
    "pixel_second_opinion": (True, True),
    "ingest_table": (True, True),
    "define_cohort": (True, False),
    "export_cohort": (True, True),
    "flow_diagram": (True, True),
    "plan_batch": (True, True),
    "extract_lesion_volume": (True, True),
    "merge_biomarkers": (True, True),
}

# A plain identifier, as the core accepts it in requires_user_reply.
_TOOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")


def _listed_tools() -> list[Tool]:
    """The tools as an MCP client lists them (tools/list over a session)."""

    async def run() -> list[Tool]:
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:  # pyright: ignore[reportPrivateUsage]
            return (await client.list_tools()).tools

    return anyio.run(run)


def _label() -> dict[str, Any]:
    """The ``org.medmcp.stack`` label of the Dockerfile, parsed."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    found = re.search(r"^LABEL org\.medmcp\.stack='(.*)'$", text, re.MULTILINE)
    assert found is not None
    return json.loads(found.group(1))


def test_every_listed_tool_is_pinned() -> None:
    """A new tool must get its hints decided here, not inherit none."""
    assert {tool.name for tool in _listed_tools()} == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_tool_declares_all_four_hints(name: str) -> None:
    """Explicit booleans for all four hints, with the intended values."""
    tool = next(tool for tool in _listed_tools() if tool.name == name)
    assert tool.annotations is not None
    destructive, idempotent = EXPECTED[name]
    hints = tool.annotations.model_dump(
        include={"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
    )
    assert hints == {
        "readOnlyHint": False,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
        "openWorldHint": False,
    }


def test_label_lists_the_user_reply_tools() -> None:
    """The label parses and lists confirm_selection, a registered tool, as requires_user_reply."""
    label = _label()
    tools = label["requires_user_reply"]
    assert tools == ["confirm_selection"]
    assert all(isinstance(name, str) and _TOOL_NAME.fullmatch(name) for name in tools)
    assert set(tools) <= {tool.name for tool in _listed_tools()}


def test_only_tools_with_a_user_reply_argument_are_listed() -> None:
    """Exactly the tools that take the user's verbatim reply need it."""
    takes_reply = {
        tool.name
        for tool in _listed_tools()
        if "user_reply" in tool.inputSchema.get("properties", {})
    }
    assert takes_reply == set(_label()["requires_user_reply"])
