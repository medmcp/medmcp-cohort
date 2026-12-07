"""MCP server entrypoint for medmcp-cohort.

Exposes dataset tools that index an imaging folder into a per-series table and
answer questions from it, and cohort tools that select and assemble patients into
an AnnData ``.h5ad`` cohort carried through the workspace between calls. Every
statistic, table and figure is computed in medmcp-stats on the CSV that
``export_cohort`` writes. See README.md for the full workflow.
"""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_cohort import __version__
from medmcp_cohort.effects import ToolEffect, tool_effect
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
from medmcp_cohort.tools.disability import ms_disability_events
from medmcp_cohort.tools.export import export_cohort
from medmcp_cohort.tools.flow import flow_diagram
from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.review import confirm_selection, review_selection
from medmcp_cohort.tools.transform import transform_table

mcp = FastMCP("medmcp-cohort")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

# Register tools here — one add_tool call per domain tool. This stack selects and
# assembles data; every test, model, table and figure (Table 1, regression,
# survival, imputation, comparisons, correlations, plots) lives in medmcp-stats,
# which works on the CSV that export_cohort writes. The engine code of the former
# correlate / compare_groups / plot tools stays here for scripts/validate_*.py.
#
# Every tool declares its effect for the approval card (effects.py, which sets
# readOnlyHint and destructiveHint from it) and the other two standard MCP hints
# explicitly; a client that knows no stack or tool names (the MedMCP core in
# plan-first mode) treats the tool by them:
#
# - effect "writes_new" for every tool, so none is read-only: each one writes a
#   table, record or figure, and every tool that reads a series index first
#   rebuilds it when it is out of date (index_upkeep.refresh_if_stale), which
#   writes and archives files.
# - None is destructive: that needs a call that can delete, move or change a file
#   this stack did not create itself (source data, a user's own file).
#   Re-creating a tool's own fixed-name results in its output folder, cleaning up
#   its own derived side files, and moving earlier results into ``archive/`` are
#   not destructive: the core asks before a call whose output path already
#   exists. No tool writes into or deletes from the data it reads (scans, masks,
#   tables, cohorts).
# - idempotentHint: True when the same call again, on unchanged inputs, rewrites
#   the same content and nothing else. False when each call adds something (an
#   archive folder, a timestamped record).
# - openWorldHint: False everywhere. The image runs without network; BiomedCLIP
#   is baked in and read offline.
#
# tests/test_tool_annotations.py pins every value below.


def _writes_new(*, idempotent: bool) -> ToolEffect:
    """Registration arguments of a tool that writes files, without network."""
    effect = tool_effect("writes_new")
    effect["annotations"] = effect["annotations"].model_copy(
        update={"idempotentHint": idempotent, "openWorldHint": False}
    )
    return effect


# Dataset tools first: they answer the questions every session starts with (what
# is in this folder, which series). Each reads scans only by header or pixels and
# writes into the index folder (<dataset>/.medmcp/ by default) or output_dir. The
# convention keeps a data folder's index there (its DATASET_DIR), so these tools
# write no sidecars: the index summary records what made it.
#
# Writes series_index.csv, dataset_summary.json and its side tables; removes its
# own stale side tables (key_values_*, json_table_*, index_problems.csv); a
# differing earlier index is moved to archive/. Same dataset, same files.
mcp.add_tool(index_dataset, **_writes_new(idempotent=True))
# Re-creates its own sessions.csv, availability.csv, missing_required.csv,
# groups_by_*.csv ... next to the index (or in output_dir).
mcp.add_tool(summarize_dataset, **_writes_new(idempotent=True))
# Writes <name>_series.csv and <name>_criteria.json; an earlier selection of that
# name (with its review and confirmation) is moved to archive/, not overwritten.
# Not idempotent: each repeat archives the previous copy and records a new time.
mcp.add_tool(select_series, **_writes_new(idempotent=False))
# Re-creates its own query_groups.csv with each grouped query.
mcp.add_tool(query_index, **_writes_new(idempotent=True))
# Writes <name>_review_DRAFT.csv/.json/.html; the earlier review of that selection is
# moved to archive/. Each call archives again and timestamps the record.
mcp.add_tool(review_selection, **_writes_new(idempotent=False))
# Writes the roll-out manifest <name>_confirmed.csv and its provenance record
# (timestamped); an earlier confirmation is moved to archive/. Runs only with the
# user's verbatim reply ("requires_user_reply" in the image label).
mcp.add_tool(confirm_selection, **_writes_new(idempotent=False))
# Re-creates its own discrepancies.csv next to the index (or in output_dir);
# deep_check only reads pixels.
mcp.add_tool(check_dataset, **_writes_new(idempotent=True))
# Re-create their own pixel-hint tables next to the index; the scans are only
# read. The model runs on CPU, deterministically.
mcp.add_tool(identify_body_regions, **_writes_new(idempotent=True))
mcp.add_tool(pixel_second_opinion, **_writes_new(idempotent=True))
# Cohort tools: their own fixed output names (MedMCP's file convention, _outputs.py)
# in <workspace>/results/medmcp/cohort/, or in the output_dir the caller names;
# every file gets a .json sidecar (<name>.json, <name>_provenance.json for a JSON
# result) that the same call rewrites. The input tables, cohorts, masks and scan
# folders are only read.
# Writes <table stem>.h5ad (the input is a CSV/TSV/XLSX/JSON).
mcp.add_tool(ingest_table, **_writes_new(idempotent=True))
# Writes <name>.h5ad, <name>_flow-figure.png and <name>_flow.json; the default
# name is <input name>_filtered, and a name whose .h5ad is the input is refused,
# so the input cohort is never overwritten.
mcp.add_tool(define_cohort, **_writes_new(idempotent=True))
# Writes <cohort stem>_clinical.csv; with scans_dir the folder
# <cohort stem>_export/ (or output_dir) with clinical.csv, copying or linking scan
# folders and keeping any that already exist; the source scans are only read.
mcp.add_tool(export_cohort, **_writes_new(idempotent=True))
# Writes <name>.png/.svg/.pdf and <name>_counts.csv; the sources are only read.
mcp.add_tool(flow_diagram, **_writes_new(idempotent=True))
# Writes <cohort stem>_batch_plan.csv.
mcp.add_tool(plan_batch, **_writes_new(idempotent=True))
# Writes <masks folder>_lesion_volumes.csv; the masks are only read.
mcp.add_tool(extract_lesion_volume, **_writes_new(idempotent=True))
# Writes <cohort stem>_merged.h5ad (never the input's own name).
mcp.add_tool(merge_biomarkers, **_writes_new(idempotent=True))
# Writes <output_path>.csv (default <first input>_transformed.csv), its sidecar
# and <output_path>.transform.json; an existing output is refused unless
# overwrite=True. The input tables are only read.
mcp.add_tool(transform_table, **_writes_new(idempotent=True))
# Writes <output_path>.csv and <output_path>.events.json; an existing output is
# refused unless overwrite=True. The visits and baseline tables are only read.
mcp.add_tool(ms_disability_events, **_writes_new(idempotent=True))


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
