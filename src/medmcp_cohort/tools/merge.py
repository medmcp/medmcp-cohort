"""Tool: merge imaging-derived biomarkers onto a clinical cohort."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from medmcp_cohort.engine import (
    load_anndata,
    merge_biomarker_table,
    read_table,
    save_anndata,
)

_MAX_REPORTED_IDS = 20


class MergeResult(TypedDict):
    """Result of merging a biomarker table onto a cohort.

    Attributes:
        anndata_path: Absolute path to the written merged ``.h5ad``.
        added_columns: Biomarker columns added to the cohort.
        id_strategy: The id-resolution strategy chosen automatically.
        coverage: Fraction of cohort subjects that received biomarker values.
        n_matched: Number of subjects matched.
        unmatched_subjects: Cohort ids with no biomarker match (truncated).
        unmatched_biomarkers: Biomarker ids with no cohort match (truncated).
        ambiguous: True if some ids were left unmatched to avoid guessing.
        _render: Mandatory display instructions for this result.
    """

    anndata_path: str
    added_columns: list[str]
    id_strategy: str
    coverage: float
    n_matched: int
    unmatched_subjects: list[str]
    unmatched_biomarkers: list[str]
    ambiguous: bool
    _render: str


def merge_biomarkers(
    cohort_path: Path,
    biomarker_table: Path,
    id_column: str,
    output_dir: Path,
    value_columns: list[str] | None = None,
    header_row: int = 0,
) -> MergeResult:
    """Merge an imaging-derived biomarker table onto a clinical cohort by subject id.

    Subject-id conventions are reconciled automatically (e.g. clinical ``1`` to
    imaging ``Patient-1``); the chosen strategy and match coverage are reported.
    Unmatched subjects receive missing values rather than being dropped.

    Args:
        cohort_path: Absolute path to the cohort ``.h5ad`` (from ``ingest_table``).
        biomarker_table: Absolute path to a ``.csv``/``.tsv``/``.xlsx`` of
            biomarkers, one row per subject.
        id_column: Column in the biomarker table holding the subject identifier.
        output_dir: Workspace directory for the merged ``.h5ad``. Writing outside
            it is not permitted.
        value_columns: Biomarker columns to merge (default: all but ``id_column``).
        header_row: Zero-based header row for the biomarker table (default 0).

    Returns:
        A :class:`MergeResult` including match coverage and unmatched ids.
    """
    adata = load_anndata(cohort_path)
    biomarkers = read_table(biomarker_table, header_row=header_row)
    merged, report = merge_biomarker_table(
        adata, biomarkers, id_column=id_column, value_columns=value_columns
    )
    dest = save_anndata(merged, Path(output_dir) / f"{Path(cohort_path).stem}_merged.h5ad")

    match = report.match
    return MergeResult(
        anndata_path=str(dest),
        added_columns=report.added_columns,
        id_strategy=match.strategy,
        coverage=round(match.coverage, 4),
        n_matched=len(match.mapping),
        unmatched_subjects=match.unmatched_left[:_MAX_REPORTED_IDS],
        unmatched_biomarkers=match.unmatched_right[:_MAX_REPORTED_IDS],
        ambiguous=match.ambiguous,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report coverage, n_matched, id_strategy, and added_columns.\n"
            "If coverage < 1.0 or ambiguous is true, STOP: show the unmatched ids and "
            "ask the user how to proceed — do not silently analyse a partial merge.\n"
            "Do not display row-level subject values.\n"
            "NEXT ACTION: once the merge is accepted, propose correlating a biomarker "
            "with a clinical score (Spearman for ordinal scores like EDSS)."
        ),
    )
