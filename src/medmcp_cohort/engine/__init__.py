"""Importable analysis engine for the cohort stack.

The MCP tools in ``medmcp_cohort.tools`` are thin adapters over this package, so
the cohort/statistics logic stays usable from plain Python (notebooks, tests,
replay) without an MCP round-trip.

Attributes are resolved lazily (PEP 562): importing this package binds no
submodule until a name is actually used. The submodules pull in ehrapy, anndata,
pandas and statsmodels — together ~8s on an aarch64 host — and the MCP server
imports every tool module at startup purely to register tool schemas, so eager
imports made each stack-discovery handshake pay the full cost before answering a
single call. Accessing one name now loads only the submodule that provides it.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# Keeps every name statically resolvable for type checkers and IDEs without
# importing anything at runtime. The `X as X` form is the explicit re-export
# idiom — it tells the linter these are the package's public surface, not
# leftovers to prune.
if TYPE_CHECKING:
    from medmcp_cohort.engine.anndata_io import (
        dataframe_to_anndata as dataframe_to_anndata,
    )
    from medmcp_cohort.engine.anndata_io import load_anndata as load_anndata
    from medmcp_cohort.engine.anndata_io import read_table as read_table
    from medmcp_cohort.engine.anndata_io import save_anndata as save_anndata
    from medmcp_cohort.engine.anndata_io import save_table as save_table
    from medmcp_cohort.engine.batch import BatchPlan as BatchPlan
    from medmcp_cohort.engine.batch import plan_batch as plan_batch
    from medmcp_cohort.engine.batch import plan_to_frame as plan_to_frame
    from medmcp_cohort.engine.cohort import FilterStep as FilterStep
    from medmcp_cohort.engine.cohort import filter_cohort as filter_cohort
    from medmcp_cohort.engine.compare import ComparisonResult as ComparisonResult
    from medmcp_cohort.engine.compare import compare_groups as compare_groups
    from medmcp_cohort.engine.dataset_index import build_series_index as build_series_index
    from medmcp_cohort.engine.dataset_index import summarise_index as summarise_index
    from medmcp_cohort.engine.dataset_query import load_index as load_index
    from medmcp_cohort.engine.dataset_query import select_from_index as select_from_index
    from medmcp_cohort.engine.dataset_query import summarize_index as summarize_index
    from medmcp_cohort.engine.export import ExportReport as ExportReport
    from medmcp_cohort.engine.export import export_cohort as export_cohort
    from medmcp_cohort.engine.geometry import plane_from_affine as plane_from_affine
    from medmcp_cohort.engine.geometry import plane_from_iop as plane_from_iop
    from medmcp_cohort.engine.identifiers import IdMatch as IdMatch
    from medmcp_cohort.engine.identifiers import parse_session as parse_session
    from medmcp_cohort.engine.identifiers import resolve_id_mapping as resolve_id_mapping
    from medmcp_cohort.engine.imaging import extract_lesion_volumes as extract_lesion_volumes
    from medmcp_cohort.engine.imaging import lesion_volume_ml as lesion_volume_ml
    from medmcp_cohort.engine.impute import impute_cohort as impute_cohort
    from medmcp_cohort.engine.merge import MergeReport as MergeReport
    from medmcp_cohort.engine.merge import merge_biomarker_table as merge_biomarker_table
    from medmcp_cohort.engine.plots import render_cohort_flow as render_cohort_flow
    from medmcp_cohort.engine.plots import render_cohort_plot as render_cohort_plot
    from medmcp_cohort.engine.qc import cohort_qc as cohort_qc
    from medmcp_cohort.engine.regression import fit_regression as fit_regression
    from medmcp_cohort.engine.series_rules import classify_contrast as classify_contrast
    from medmcp_cohort.engine.series_rules import classify_sequence as classify_sequence
    from medmcp_cohort.engine.stats import CorrelationResult as CorrelationResult
    from medmcp_cohort.engine.stats import correlate_variables as correlate_variables
    from medmcp_cohort.engine.stats import screen_correlations as screen_correlations
    from medmcp_cohort.engine.summarize import cohort_table_one as cohort_table_one
    from medmcp_cohort.engine.survival import fit_survival as fit_survival

# Public name -> submodule providing it. Kept in sync with __all__ by a test, so a
# new export cannot be added here and silently omitted (or vice versa).
_EXPORTS: dict[str, str] = {
    "BatchPlan": "batch",
    "ComparisonResult": "compare",
    "CorrelationResult": "stats",
    "ExportReport": "export",
    "FilterStep": "cohort",
    "IdMatch": "identifiers",
    "MergeReport": "merge",
    "build_series_index": "dataset_index",
    "classify_contrast": "series_rules",
    "classify_sequence": "series_rules",
    "cohort_qc": "qc",
    "cohort_table_one": "summarize",
    "compare_groups": "compare",
    "correlate_variables": "stats",
    "dataframe_to_anndata": "anndata_io",
    "export_cohort": "export",
    "extract_lesion_volumes": "imaging",
    "filter_cohort": "cohort",
    "fit_regression": "regression",
    "fit_survival": "survival",
    "impute_cohort": "impute",
    "lesion_volume_ml": "imaging",
    "load_anndata": "anndata_io",
    "load_index": "dataset_query",
    "merge_biomarker_table": "merge",
    "parse_session": "identifiers",
    "plan_batch": "batch",
    "plan_to_frame": "batch",
    "plane_from_affine": "geometry",
    "plane_from_iop": "geometry",
    "read_table": "anndata_io",
    "render_cohort_flow": "plots",
    "render_cohort_plot": "plots",
    "resolve_id_mapping": "identifiers",
    "save_anndata": "anndata_io",
    "save_table": "anndata_io",
    "screen_correlations": "stats",
    "select_from_index": "dataset_query",
    "summarise_index": "dataset_index",
    "summarize_index": "dataset_query",
}


def __getattr__(name: str) -> Any:
    """Import the submodule providing *name* on first access (PEP 562)."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value  # Cache, so later lookups skip this hook entirely.
    return value


def __dir__() -> list[str]:
    """Include the lazy exports so tab-completion and dir() still work."""
    return sorted([*globals(), *_EXPORTS])


# Spelled out rather than derived from _EXPORTS: a computed __all__ is opaque to
# static analysis (pyright reportUnsupportedDunderAll), which would cost every
# consumer accurate re-export information. test_engine_exports_match_all keeps
# the two in step.
__all__ = [
    "BatchPlan",
    "ComparisonResult",
    "CorrelationResult",
    "ExportReport",
    "FilterStep",
    "IdMatch",
    "MergeReport",
    "build_series_index",
    "classify_contrast",
    "classify_sequence",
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
    "load_index",
    "merge_biomarker_table",
    "parse_session",
    "plan_batch",
    "plan_to_frame",
    "plane_from_affine",
    "plane_from_iop",
    "read_table",
    "render_cohort_flow",
    "render_cohort_plot",
    "resolve_id_mapping",
    "save_anndata",
    "save_table",
    "screen_correlations",
    "select_from_index",
    "summarise_index",
    "summarize_index",
]
