"""Ingestion tools: turn a clinical/biomarker table into an AnnData cohort."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict


class IngestResult(TypedDict):
    """Result of ingesting a table into an AnnData cohort.

    Attributes:
        anndata_path: Absolute path to the written ``.h5ad`` cohort.
        n_subjects: Number of observations (patients/visits).
        numeric_features: Column names placed in the feature matrix ``X``.
        categorical_features: Non-numeric column names (kept in ``.obs``).
        _render: Mandatory display instructions for this result.
    """

    anndata_path: str
    n_subjects: int
    numeric_features: list[str]
    categorical_features: list[str]
    _render: str


def ingest_table(
    table_path: Path,
    output_dir: Path,
    index_col: str | None = None,
    header_row: int = 0,
    session_col: str | None = None,
    sheet: str | None = None,
) -> IngestResult:
    """Ingest a clinical/biomarker CSV/TSV/XLSX/XLS into an AnnData cohort (.h5ad).

    Patients (or patient-visits) become observations; numeric columns become the
    feature matrix and every column is retained for grouping and analysis.

    Args:
        table_path: Absolute path to the input ``.csv``/``.tsv``/``.xlsx``/``.xls`` table.
        output_dir: Workspace directory for the output ``.h5ad``. Writing
            outside this directory is not permitted.
        index_col: Optional column to use as the subject identifier/index.
        header_row: Zero-based row holding the column names (default 0; use when a
            sheet has a title row above the header).
        session_col: Optional session/timepoint column for longitudinal data;
            observations are then keyed by subject and session.
        sheet: Excel sheet name (default: the first sheet). The dataset's table
            inventory names a workbook's sheets.

    Returns:
        An :class:`IngestResult` describing the written cohort.
    """
    from medmcp_cohort.engine.drafts import refuse_draft

    # A DRAFT review is not a selection or a data table: refuse it with the
    # confirm_selection call instead of reading it.
    refuse_draft([table_path], what="ingest_table")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import dataframe_to_anndata, read_table, save_anndata

    frame = read_table(table_path, header_row=header_row, sheet=sheet)
    adata = dataframe_to_anndata(frame, index_col=index_col, session_col=session_col)
    dest = save_anndata(adata, Path(output_dir) / f"{Path(table_path).stem}.h5ad")

    numeric = [str(name) for name in adata.var_names]
    categorical = [col for col in map(str, adata.obs.columns) if col not in numeric]
    return IngestResult(
        anndata_path=str(dest),
        n_subjects=int(adata.n_obs),
        numeric_features=numeric,
        categorical_features=categorical,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report: n_subjects, the numeric_features and categorical_features lists, "
            "and the anndata_path.\n"
            "Do NOT display any subject identifiers or row-level values.\n"
            "NEXT ACTION: assemble the cohort (merge_biomarkers, define_cohort), then "
            "export_cohort (no scans_dir); every statistic, table or figure is a "
            "medmcp-stats tool on its clinical_path. A table that needs no merging or "
            "selection can go to medmcp-stats directly."
        ),
    )
