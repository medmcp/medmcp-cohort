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
# Every tool declares all four standard MCP hints explicitly; a client that knows
# no stack or tool names (the MedMCP core in plan-first mode) treats the tool by
# them:
#
# - readOnlyHint: no tool here is read-only. Each one writes a table, record or
#   figure, and every tool that reads a series index first rebuilds it when it is
#   out of date (index_upkeep.refresh_if_stale), which writes and archives files.
# - destructiveHint: True only when a call can overwrite or delete a file this
#   stack did not create itself (source data, a user's own file). Re-creating a
#   tool's own fixed-name results in its output folder, cleaning up its own
#   derived side files, and moving earlier results into ``archive/`` are not
#   destructive: the core asks before a call whose output path already exists.
#   No tool writes into or deletes from the data it reads (scans, masks, tables);
#   the only destructive tool is define_cohort, whose default output can be its
#   own input (see below).
# - idempotentHint: True when the same call again, on unchanged inputs, rewrites
#   the same content and nothing else. False when each call adds something (an
#   archive folder, a timestamped record) or can change its own input.
# - openWorldHint: False everywhere. The image runs without network; BiomedCLIP
#   is baked in and read offline.
#
# tests/test_tool_annotations.py pins every value below.


def _hints(*, destructive: bool, idempotent: bool) -> ToolAnnotations:
    """Annotations of a tool that writes files, without network."""
    return ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=destructive,
        idempotentHint=idempotent,
        openWorldHint=False,
    )


# Dataset tools first: they answer the questions every session starts with (what
# is in this folder, which series). Each reads scans only by header or pixels and
# writes into the index folder (<dataset>/.medmcp/ by default) or output_dir.
#
# Writes series_index.csv, dataset_summary.json and its side tables; removes its
# own stale side tables (key_values_*, json_table_*, index_problems.csv); a
# differing earlier index is moved to archive/. Same dataset, same files.
mcp.add_tool(index_dataset, annotations=_hints(destructive=False, idempotent=True))
# Re-creates its own sessions.csv, availability.csv, missing_required.csv,
# groups_by_*.csv ... next to the index (or in output_dir).
mcp.add_tool(summarize_dataset, annotations=_hints(destructive=False, idempotent=True))
# Writes <name>_series.csv and <name>_criteria.json; an earlier selection of that
# name (with its review and confirmation) is moved to archive/, not overwritten.
# Not idempotent: each repeat archives the previous copy and records a new time.
mcp.add_tool(select_series, annotations=_hints(destructive=False, idempotent=False))
# Re-creates its own query_groups.csv with each grouped query.
mcp.add_tool(query_index, annotations=_hints(destructive=False, idempotent=True))
# Writes <name>_review.csv/.json/.html; the earlier review of that selection is
# moved to archive/. Each call archives again and timestamps the record.
mcp.add_tool(review_selection, annotations=_hints(destructive=False, idempotent=False))
# Writes the roll-out manifest <name>_confirmed.csv and its provenance record
# (timestamped); an earlier confirmation is moved to archive/. Runs only with the
# user's verbatim reply ("requires_user_reply" in the image label).
mcp.add_tool(confirm_selection, annotations=_hints(destructive=False, idempotent=False))
# Re-creates its own discrepancies.csv next to the index (or in output_dir);
# deep_check only reads pixels.
mcp.add_tool(check_dataset, annotations=_hints(destructive=False, idempotent=True))
# Re-create their own pixel-hint tables next to the index; the scans are only
# read. The model runs on CPU, deterministically.
mcp.add_tool(identify_body_regions, annotations=_hints(destructive=False, idempotent=True))
mcp.add_tool(pixel_second_opinion, annotations=_hints(destructive=False, idempotent=True))
# Cohort tools: their own fixed output names in the caller's output_dir; the
# input tables, cohorts, masks and scan folders are only read.
# Writes <output_dir>/<table stem>.h5ad (the input is a CSV/TSV/XLSX).
mcp.add_tool(ingest_table, annotations=_hints(destructive=False, idempotent=True))
# Writes <name>.h5ad, <name>_flow.png and <name>_flow.json. Destructive: with the
# default name and the cohort's own folder as output_dir, the output is the input
# (cohort.h5ad, possibly a cohort the user brought), which is overwritten in
# place by its filtered subset. Not idempotent for the same reason: a repeat
# filters the filtered cohort and rewrites the flow with other counts.
mcp.add_tool(define_cohort, annotations=_hints(destructive=True, idempotent=False))
# Writes <output_dir>/clinical.csv; copies or links scan folders, keeping any
# that already exist; the source scans are only read.
mcp.add_tool(export_cohort, annotations=_hints(destructive=False, idempotent=True))
# Writes <name>.png/.svg/.pdf and <name>_counts.csv; the sources are only read.
mcp.add_tool(flow_diagram, annotations=_hints(destructive=False, idempotent=True))
# Writes <output_dir>/batch_plan.csv.
mcp.add_tool(plan_batch, annotations=_hints(destructive=False, idempotent=True))
# Writes <output_dir>/lesion_volumes.csv; the masks are only read.
mcp.add_tool(extract_lesion_volume, annotations=_hints(destructive=False, idempotent=True))
# Writes <output_dir>/<cohort stem>_merged.h5ad (never the input's own name).
mcp.add_tool(merge_biomarkers, annotations=_hints(destructive=False, idempotent=True))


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
