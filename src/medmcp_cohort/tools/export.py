"""Tool: materialize a cohort as a directory (filtered CSV + imaging files)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.workspace import check_output_inside

_MAX_REPORTED = 20


class ExportResult(TypedDict):
    """Result of exporting a cohort to a directory.

    Attributes:
        output_dir: The directory written to.
        clinical_path: Path to the filtered clinical CSV (only the cohort's rows).
        sidecar_path: Its ``.json`` sidecar: the cohort, scans_dir, copy_mode and
            the folders placed.
        n_rows: Rows in the filtered clinical table.
        n_copied: Imaging folders placed.
        copy_mode: ``"copy"`` or ``"symlink"``.
        missing: Cohort subjects/sessions with no matching imaging folder (truncated).
        _render: Mandatory display instructions for this result.
    """

    output_dir: str
    clinical_path: str
    sidecar_path: str | None
    n_rows: int
    n_copied: int
    copy_mode: str
    missing: list[str]
    _render: str


def export_cohort(
    cohort_path: Path,
    output_dir: Path | None = None,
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
        output_dir: Optional; leave it out. Without ``scans_dir`` the CSV is
            ``results/medmcp/cohort/<cohort name>_clinical.csv``; with ``scans_dir``
            the export is a folder ``results/medmcp/cohort/<cohort name>_export/``
            holding ``clinical.csv`` and the scan folders. A folder given is used
            as it is (created if needed) and holds the same files.
        scans_dir: Optional imaging tree (``<subject>/`` or
            ``<subject>/<session>/`` folders) to copy the matching folders from.
        copy_mode: ``"copy"`` (portable duplicate) or ``"symlink"`` (no duplication).

    Returns:
        An :class:`ExportResult`.
    """
    check_output_inside(output_dir, "output_dir")
    from medmcp_cohort.engine.drafts import refuse_draft

    # A DRAFT review is not a selection or a data table: refuse it with the
    # confirm_selection call instead of reading it.
    refuse_draft([cohort_path, scans_dir], what="export_cohort")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import export_cohort as _export_cohort
    from medmcp_cohort.engine import load_anndata

    adata = load_anndata(cohort_path)
    name = _files.stem(cohort_path)
    if scans_dir is None:
        # Just the table: a result like any other, named after its cohort.
        csv = _files.output_path(f"{name}_clinical", ".csv", output_dir=output_dir)
        folder, clinical_name = csv.parent, csv.name
    else:
        # A folder to share or process: the table and the scans together, with the
        # fixed layout a reader of an export expects (clinical.csv, <subject>/).
        folder = _files.output_folder(f"{name}_export", output_dir=output_dir)
        clinical_name = "clinical.csv"
    report = _export_cohort(
        adata, folder, scans_dir=scans_dir, copy_mode=copy_mode, clinical_name=clinical_name
    )
    sidecar = _files.sidecar(
        Path(report.clinical_path),
        tool="export_cohort",
        sources=[cohort_path] if scans_dir is None else [cohort_path, scans_dir],
        parameters={"scans_dir": scans_dir, "copy_mode": copy_mode},
        extra={"ScanFolders": report.copied} if scans_dir is not None else None,
    )
    return ExportResult(
        output_dir=str(folder.resolve()),
        clinical_path=str(Path(report.clinical_path).resolve()),
        sidecar_path=sidecar,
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
