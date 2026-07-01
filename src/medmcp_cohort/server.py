"""MCP server entrypoint for medmcp-cohort.

Exposes cohort-analysis tools that operate on an AnnData ``.h5ad`` cohort carried
through the workspace between calls. See README.md for the full workflow.
"""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_cohort.tools.batch import plan_batch
from medmcp_cohort.tools.cohort import define_cohort
from medmcp_cohort.tools.compare import compare_groups
from medmcp_cohort.tools.export import export_cohort
from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.impute import impute
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.plots import plot
from medmcp_cohort.tools.qc import qc_report
from medmcp_cohort.tools.regression import regress
from medmcp_cohort.tools.screen import correlate_many
from medmcp_cohort.tools.stats import correlate
from medmcp_cohort.tools.summarize import summarize_cohort
from medmcp_cohort.tools.survival import survival

mcp = FastMCP("medmcp-cohort")

# Register tools here — one add_tool call per domain tool.
mcp.add_tool(ingest_table)
mcp.add_tool(define_cohort)
mcp.add_tool(export_cohort)
mcp.add_tool(plan_batch)
mcp.add_tool(impute)
mcp.add_tool(extract_lesion_volume)
mcp.add_tool(merge_biomarkers)
mcp.add_tool(qc_report)
mcp.add_tool(summarize_cohort)
mcp.add_tool(correlate)
mcp.add_tool(correlate_many)
mcp.add_tool(regress)
mcp.add_tool(compare_groups)
mcp.add_tool(survival)
mcp.add_tool(plot)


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
