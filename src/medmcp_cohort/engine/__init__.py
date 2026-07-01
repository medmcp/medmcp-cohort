"""Importable analysis engine for the cohort stack.

The MCP tools in ``medmcp_cohort.tools`` are thin adapters over this package, so
the cohort/statistics logic stays usable from plain Python (notebooks, tests,
replay) without an MCP round-trip.
"""

from medmcp_cohort.engine.anndata_io import (
    dataframe_to_anndata,
    load_anndata,
    read_table,
    save_anndata,
    save_table,
)
from medmcp_cohort.engine.batch import BatchPlan, plan_batch, plan_to_frame
from medmcp_cohort.engine.cohort import FilterStep, filter_cohort
from medmcp_cohort.engine.compare import ComparisonResult, compare_groups
from medmcp_cohort.engine.export import ExportReport, export_cohort
from medmcp_cohort.engine.identifiers import IdMatch, parse_session, resolve_id_mapping
from medmcp_cohort.engine.imaging import extract_lesion_volumes, lesion_volume_ml
from medmcp_cohort.engine.impute import impute_cohort
from medmcp_cohort.engine.merge import MergeReport, merge_biomarker_table
from medmcp_cohort.engine.plots import render_cohort_flow, render_cohort_plot
from medmcp_cohort.engine.qc import cohort_qc
from medmcp_cohort.engine.regression import fit_regression
from medmcp_cohort.engine.stats import (
    CorrelationResult,
    correlate_variables,
    screen_correlations,
)
from medmcp_cohort.engine.summarize import cohort_table_one
from medmcp_cohort.engine.survival import fit_survival

__all__ = [
    "BatchPlan",
    "ComparisonResult",
    "CorrelationResult",
    "ExportReport",
    "FilterStep",
    "IdMatch",
    "MergeReport",
    "cohort_qc",
    "cohort_table_one",
    "compare_groups",
    "correlate_variables",
    "dataframe_to_anndata",
    "export_cohort",
    "extract_lesion_volumes",
    "filter_cohort",
    "fit_regression",
    "fit_survival",
    "impute_cohort",
    "lesion_volume_ml",
    "load_anndata",
    "merge_biomarker_table",
    "parse_session",
    "plan_batch",
    "plan_to_frame",
    "read_table",
    "render_cohort_flow",
    "render_cohort_plot",
    "resolve_id_mapping",
    "save_anndata",
    "save_table",
    "screen_correlations",
]
