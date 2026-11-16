"""Tool: materialize a cohort as a directory (filtered CSV + imaging files)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict

_MAX_REPORTED = 20


class ExportResult(TypedDict):
    """Result of exporting a cohort to a directory.

    Attributes:
        output_dir: The directory written to.
        clinical_path: Path to the filtered clinical CSV (only the cohort's rows).
        n_rows: Rows in the filtered clinical table.
        n_copied: Imaging folders placed.
        copy_mode: ``"copy"`` or ``"symlink"``.
        missing: Cohort subjects/sessions with no matching imaging folder (truncated).
        _render: Mandatory display instructions for this result.
    """

    output_dir: str
    clinical_path: str
    n_rows: int
    n_copied: int
    copy_mode: str
    missing: list[str]
    _render: str


def export_cohort(
    cohort_path: Path,
    output_dir: Path,
    scans_dir: Path | None = None,
    copy_mode: Literal["copy", "symlink"] = "copy",
) -> ExportResult:
    """Write a cohort's filtered clinical CSV and copy its imaging into a directory.

    Use this after ``define_cohort`` to materialize the sub-cohort — do **not**
    hand-copy files. Without ``scans_dir`` it writes only the CSV, which is the
    hand-off for every statistic, table and figure, all of which are medmcp-stats
    tools: one row per patient (or visit) with every clinical and merged-biomarker
    column. The clinical
    CSV contains only the cohort's rows; imaging folders are matched by subject
    (and session, for longitudinal cohorts) via id-resolution, so no paths are
    guessed.

    Args:
        cohort_path: Absolute path to the (filtered) cohort ``.h5ad``.
        output_dir: Destination directory (created if needed). Must be within the
            workspace.
        scans_dir: Optional imaging tree (``<subject>/`` or
            ``<subject>/<session>/`` folders) to copy the matching folders from.
        copy_mode: ``"copy"`` (portable duplicate) or ``"symlink"`` (no duplication).

    Returns:
        An :class:`ExportResult`.
    """
    from medmcp_cohort.engine.drafts import refuse_draft

    # A DRAFT review is not a selection or a data table: refuse it with the
    # confirm_selection call instead of reading it.
    refuse_draft([cohort_path, scans_dir], what="export_cohort")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import export_cohort as _export_cohort
    from medmcp_cohort.engine import load_anndata

    adata = load_anndata(cohort_path)
    report = _export_cohort(adata, output_dir, scans_dir=scans_dir, copy_mode=copy_mode)
    return ExportResult(
        output_dir=str(output_dir),
        clinical_path=report.clinical_path,
        n_rows=report.n_rows,
        n_copied=len(report.copied),
        copy_mode=copy_mode,
        missing=report.missing[:_MAX_REPORTED],
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report the output_dir, n_rows in the filtered clinical CSV, and n_copied "
            "imaging folders. If scans_dir was given and 'missing' is non-empty, say which "
            "subjects had no imaging (e.g. held-out subjects) rather than implying all were "
            "copied.\n"
            "Do not display row-level subject values.\n"
            "NEXT ACTION: the exported directory is ready to share or process. For any "
            "statistic, table or figure pass clinical_path as table_path to the "
            "medmcp-stats tools (describe_table, table_one, compare_groups, correlate, "
            "regress, survival_analysis, impute, make_figure)."
        ),
    )
