"""Every tool declares its effect and the MCP hints; the label names the user-reply tools.

A client that knows no stack or tool names (the MedMCP core in plan-first mode)
treats a tool by its effect (``_meta["org.medmcp/effect"]``) and its
``ToolAnnotations`` as listed over MCP and by the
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

from medmcp_cohort.effects import EFFECT_META_KEY, Effect
from medmcp_cohort.server import mcp

ROOT = Path(__file__).resolve().parents[1]

# (effect, idempotentHint); openWorldHint is False for every tool.
EXPECTED: dict[str, tuple[Effect, bool]] = {
    "index_dataset": ("writes_new", True),
    "summarize_dataset": ("writes_new", True),
    "select_series": ("writes_new", False),
    "query_index": ("writes_new", True),
    "review_selection": ("writes_new", False),
    "confirm_selection": ("writes_new", False),
    "check_dataset": ("writes_new", True),
    "identify_body_regions": ("writes_new", True),
    "pixel_second_opinion": ("writes_new", True),
    "ingest_table": ("writes_new", True),
    "define_cohort": ("writes_new", True),
    "export_cohort": ("writes_new", True),
    "flow_diagram": ("writes_new", True),
    "plan_batch": ("writes_new", True),
    "extract_lesion_volume": ("writes_new", True),
    "merge_biomarkers": ("writes_new", True),
    "transform_table": ("writes_new", True),
    "ms_disability_events": ("writes_new", True),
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
    """A new tool must get its effect and hints decided here, not inherit none."""
    assert {tool.name for tool in _listed_tools()} == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_tool_declares_its_effect_and_all_four_hints(name: str) -> None:
    """The effect in ``_meta`` and explicit booleans for all four hints that follow."""
    tool = next(tool for tool in _listed_tools() if tool.name == name)
    effect, idempotent = EXPECTED[name]
    assert tool.meta == {EFFECT_META_KEY: effect}
    assert tool.annotations is not None
    hints = tool.annotations.model_dump(
        include={"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
    )
    assert hints == {
        "readOnlyHint": effect == "read_only",
        "destructiveHint": effect == "destructive",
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


def _ingested(tmp_path: Path) -> Path:
    import pandas as pd

    from medmcp_cohort.tools.ingest import ingest_table

    table = tmp_path / "cohort.csv"
    ages = [30, 40, 50, 60, 70, 80]
    pd.DataFrame({"subject_id": [f"s{i}" for i in range(6)], "age": ages}).to_csv(
        table, index=False
    )
    return Path(ingest_table(table, tmp_path, index_col="subject_id")["anndata_path"])


_OVER_55 = [{"variable": "age", "op": ">", "value": 55}]


def test_define_cohort_default_output_is_never_its_input(tmp_path: Path) -> None:
    """In the input's own folder the default writes <input>_filtered.h5ad beside it."""
    from medmcp_cohort.tools.cohort import define_cohort

    source = _ingested(tmp_path)
    before = source.read_bytes()
    result = define_cohort(source, _OVER_55, output_dir=tmp_path)  # type: ignore[list-item]
    assert Path(result["anndata_path"]) == tmp_path / "cohort_filtered.h5ad"
    assert (result["n_in"], result["n_out"]) == (6, 3)
    assert source.read_bytes() == before


@pytest.mark.parametrize("via", ["name", "symlink"])
def test_define_cohort_refuses_an_output_that_is_its_input(tmp_path: Path, via: str) -> None:
    """A name (or a link) that makes the output the input is refused; nothing changes."""
    from medmcp_cohort.tools.cohort import define_cohort

    source = _ingested(tmp_path)
    before = source.read_bytes()
    out = tmp_path
    if via == "symlink":
        out = tmp_path / "linked"
        out.mkdir()
        (out / "cohort.h5ad").symlink_to(source)
    with pytest.raises(ValueError, match="it is the input cohort"):
        define_cohort(source, _OVER_55, output_dir=out, name="cohort")  # type: ignore[list-item]
    assert source.read_bytes() == before
    assert not (out / "cohort_flow.json").exists()
