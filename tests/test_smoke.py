"""Smoke tests — the template must pass CI out of the box."""

import pytest

from medmcp_cohort import __version__
from medmcp_cohort.server import mcp


def test_version_is_string() -> None:
    """The package exposes a ``__version__`` string."""
    assert isinstance(__version__, str)
    assert __version__


@pytest.mark.asyncio
async def test_server_has_tools() -> None:
    """The MCP server exposes at least one registered tool."""
    tools = await mcp.list_tools()
    assert len(tools) > 0, "No tools registered on the MCP server"


@pytest.mark.asyncio
async def test_statistics_tools_moved_to_stats() -> None:
    """Group comparisons, correlations and plots are medmcp-stats tools, not cohort's."""
    names = {tool.name for tool in await mcp.list_tools()}
    assert {"ingest_table", "merge_biomarkers", "export_cohort", "regress"} <= names
    assert not names & {"correlate", "correlate_many", "compare_groups", "plot"}
