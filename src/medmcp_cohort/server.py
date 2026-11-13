"""MCP server entrypoint for medmcp-cohort.

Exposes dataset tools that index an imaging folder into a per-series table and
answer questions from it, and cohort-analysis tools that operate on an AnnData
``.h5ad`` cohort carried through the workspace between calls. See README.md for
the full workflow.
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
    select_series,
    summarize_dataset,
)
from medmcp_cohort.tools.export import export_cohort
from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.impute import impute
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.qc import qc_report
from medmcp_cohort.tools.regression import regress
from medmcp_cohort.tools.summarize import summarize_cohort
from medmcp_cohort.tools.survival import survival

mcp = FastMCP("medmcp-cohort")

# Register tools here — one add_tool call per domain tool. Group comparisons,
# correlations and figures live in medmcp-stats, which works on the CSV that
# export_cohort writes; their engine code stays here for scripts/validate_*.py.
#
# The dataset tools come first: they answer the questions every session starts
# with (what is in this folder, which series). They write tables into the working
# folder but never change or delete data, and the same call gives the same result.
_DATASET_TOOL = ToolAnnotations(destructiveHint=False, idempotentHint=True, openWorldHint=False)
mcp.add_tool(index_dataset, annotations=_DATASET_TOOL)
mcp.add_tool(summarize_dataset, annotations=_DATASET_TOOL)
mcp.add_tool(select_series, annotations=_DATASET_TOOL)
mcp.add_tool(check_dataset, annotations=_DATASET_TOOL)
mcp.add_tool(identify_body_regions, annotations=_DATASET_TOOL)
mcp.add_tool(ingest_table)
mcp.add_tool(define_cohort)
mcp.add_tool(export_cohort)
mcp.add_tool(plan_batch)
mcp.add_tool(impute)
mcp.add_tool(extract_lesion_volume)
mcp.add_tool(merge_biomarkers)
mcp.add_tool(qc_report)
mcp.add_tool(summarize_cohort)
mcp.add_tool(regress)
mcp.add_tool(survival)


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
