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
# them. They are deliberately conservative:
#
# - readOnlyHint: no tool here is read-only. Each one writes a table, record or
#   figure, and every tool that reads a series index first rebuilds it when it is
#   out of date (index_upkeep.refresh_if_stale), which writes and archives files.
# - destructiveHint: True when a call can overwrite or delete a file that is
#   already there — a fixed output name in a folder the caller chooses
#   (``cohort.h5ad``, ``clinical.csv``, ``discrepancies.csv`` ...), or an earlier
#   result of the same tool made with other arguments. False only for the
#   selection tools, which move every earlier file of the same name into
#   ``archive/`` (with ARCHIVED.txt) instead of replacing or deleting it.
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
# is in this folder, which series).
#
# Writes series_index.csv, dataset_summary.json and side tables into .medmcp/ or
# output_dir. A differing earlier index is archived, but in a folder without one
# it overwrites those names and deletes key_values_*/json_table_* files and
# index_problems.csv left there. Same dataset, same files.
mcp.add_tool(index_dataset, annotations=_hints(destructive=True, idempotent=True))
# Overwrites sessions.csv, availability.csv, missing_required.csv, groups_by_*.csv
# ... next to the index (or in output_dir); a call with another require/group_by/
# collection replaces the earlier tables.
mcp.add_tool(summarize_dataset, annotations=_hints(destructive=True, idempotent=True))
# Writes <name>_series.csv and <name>_criteria.json; an earlier selection of that
# name (with its review and confirmation) is moved to archive/, not overwritten.
# Not idempotent: each repeat archives the previous copy and records a new time.
mcp.add_tool(select_series, annotations=_hints(destructive=False, idempotent=False))
# Overwrites query_groups.csv with each grouped query.
mcp.add_tool(query_index, annotations=_hints(destructive=True, idempotent=True))
# Writes <name>_review.csv/.json/.html; the earlier review of that selection is
# moved to archive/. Each call archives again and timestamps the record.
mcp.add_tool(review_selection, annotations=_hints(destructive=False, idempotent=False))
# Writes the roll-out manifest <name>_confirmed.csv and its provenance record
# (timestamped); an earlier confirmation is moved to archive/. Runs only with the
# user's verbatim reply ("requires_user_reply" in the image label).
mcp.add_tool(confirm_selection, annotations=_hints(destructive=False, idempotent=False))
# Overwrites discrepancies.csv next to the index (or in output_dir).
mcp.add_tool(check_dataset, annotations=_hints(destructive=True, idempotent=True))
# Overwrite their pixel-hint tables next to the index; another collection or
# max_series replaces the earlier table. The model runs on CPU, deterministically.
mcp.add_tool(identify_body_regions, annotations=_hints(destructive=True, idempotent=True))
mcp.add_tool(pixel_second_opinion, annotations=_hints(destructive=True, idempotent=True))
# Cohort tools: fixed output names in the caller's output_dir.
# Overwrites <output_dir>/<table stem>.h5ad.
mcp.add_tool(ingest_table, annotations=_hints(destructive=True, idempotent=True))
# Overwrites <name>.h5ad, <name>_flow.png and <name>_flow.json. Not idempotent:
# with the default name the output can be its own input (cohort.h5ad), so a repeat
# filters the filtered cohort and rewrites the flow with other counts.
mcp.add_tool(define_cohort, annotations=_hints(destructive=True, idempotent=False))
# Overwrites <output_dir>/clinical.csv; scan folders that already exist are kept.
mcp.add_tool(export_cohort, annotations=_hints(destructive=True, idempotent=True))
# Overwrites <name>.png/.svg/.pdf and <name>_counts.csv.
mcp.add_tool(flow_diagram, annotations=_hints(destructive=True, idempotent=True))
# Overwrites <output_dir>/batch_plan.csv.
mcp.add_tool(plan_batch, annotations=_hints(destructive=True, idempotent=True))
# Overwrites <output_dir>/lesion_volumes.csv.
mcp.add_tool(extract_lesion_volume, annotations=_hints(destructive=True, idempotent=True))
# Overwrites <output_dir>/<cohort stem>_merged.h5ad.
mcp.add_tool(merge_biomarkers, annotations=_hints(destructive=True, idempotent=True))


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
