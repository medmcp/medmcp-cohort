"""Smoke tests — the template must pass CI out of the box."""

import pytest

from medmcp_cohort import __version__
from medmcp_cohort.server import mcp

EXPECTED_TOOLS = {
    "index_dataset",
    "summarize_dataset",
    "select_series",
    "query_index",
    "review_selection",
    "confirm_selection",
    "check_dataset",
    "identify_body_regions",
    "pixel_second_opinion",
    "ingest_table",
    "define_cohort",
    "export_cohort",
    "flow_diagram",
    "plan_batch",
    "extract_lesion_volume",
    "merge_biomarkers",
    "transform_table",
    "ms_disability_events",
}


def test_version_is_string() -> None:
    """The package exposes a ``__version__`` string."""
    assert isinstance(__version__, str)
    assert __version__


def test_version_comes_from_pyproject() -> None:
    """pyproject.toml is the single source of the version; nothing restates it."""
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    assert __version__ == tomllib.loads(pyproject.read_text())["project"]["version"]


def test_server_reports_the_stack_version() -> None:
    """The MCP handshake names this stack's version, not the mcp library's."""
    options = mcp._mcp_server.create_initialization_options()  # pyright: ignore[reportPrivateUsage]
    assert options.server_version == __version__


@pytest.mark.asyncio
async def test_server_has_tools() -> None:
    """The MCP server exposes at least one registered tool."""
    tools = await mcp.list_tools()
    assert len(tools) > 0, "No tools registered on the MCP server"


@pytest.mark.asyncio
async def test_registers_exactly_the_dataset_and_cohort_tools() -> None:
    """Selecting and assembling data only; every statistic is a medmcp-stats tool."""
    names = sorted(tool.name for tool in await mcp.list_tools())
    assert names == sorted(EXPECTED_TOOLS)


@pytest.mark.asyncio
async def test_statistics_tools_moved_to_stats() -> None:
    """Tests, models, tables and plots are medmcp-stats tools, not cohort's."""
    names = {tool.name for tool in await mcp.list_tools()}
    assert not names & {
        "correlate",
        "correlate_many",
        "compare_groups",
        "plot",
        "qc_report",
        "summarize_cohort",
        "regress",
        "survival",
        "impute",
    }
