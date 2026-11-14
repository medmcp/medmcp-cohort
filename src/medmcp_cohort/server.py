"""MCP server entrypoint for medmcp-cohort.

Exposes dataset tools that index an imaging folder into a per-series table and
answer questions from it, and cohort tools that select and assemble patients into
an AnnData ``.h5ad`` cohort carried through the workspace between calls. Every
statistic, table and figure is computed in medmcp-stats on the CSV that
``export_cohort`` writes. See README.md for the full workflow.
"""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from medmcp_cohort.tools.batch import plan_batch
from medmcp_cohort.tools.cohort import define_cohort
from medmcp_cohort.tools.dataset import (
    check_dataset,
    identify_body_regions,
    index_dataset,
    pixel_second_opinion,
    query_index,
    select_series,
    summarize_dataset,
)
from medmcp_cohort.tools.export import export_cohort
from medmcp_cohort.tools.flow import flow_diagram
from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.review import confirm_selection, review_selection

mcp = FastMCP("medmcp-cohort")

# Register tools here — one add_tool call per domain tool. This stack selects and
# assembles data; every test, model, table and figure (Table 1, regression,
# survival, imputation, comparisons, correlations, plots) lives in medmcp-stats,
# which works on the CSV that export_cohort writes. The engine code of the former
# correlate / compare_groups / plot tools stays here for scripts/validate_*.py.
#
# The dataset tools come first: they answer the questions every session starts
# with (what is in this folder, which series). They write tables into the working
# folder but never change or delete data, and the same call gives the same result.
_DATASET_TOOL = ToolAnnotations(destructiveHint=False, idempotentHint=True, openWorldHint=False)
mcp.add_tool(index_dataset, annotations=_DATASET_TOOL)
mcp.add_tool(summarize_dataset, annotations=_DATASET_TOOL)
mcp.add_tool(select_series, annotations=_DATASET_TOOL)
mcp.add_tool(query_index, annotations=_DATASET_TOOL)
mcp.add_tool(review_selection, annotations=_DATASET_TOOL)
# Writes the roll-out manifest and its provenance record (with a timestamp).
mcp.add_tool(confirm_selection)
mcp.add_tool(check_dataset, annotations=_DATASET_TOOL)
mcp.add_tool(identify_body_regions, annotations=_DATASET_TOOL)
mcp.add_tool(pixel_second_opinion, annotations=_DATASET_TOOL)
mcp.add_tool(ingest_table)
mcp.add_tool(define_cohort)
mcp.add_tool(export_cohort)
mcp.add_tool(flow_diagram, annotations=_DATASET_TOOL)
mcp.add_tool(plan_batch)
mcp.add_tool(extract_lesion_volume)
mcp.add_tool(merge_biomarkers)


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-cohort",
        "command": "medmcp-cohort",
        "skills_path": str(_pkg_files("medmcp_cohort") / "skills"),
        "tool_timeout_sec": 300.0,
    }


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    mcp.run(transport="stdio")
