"""Ingestion tools: turn a clinical/biomarker table into an AnnData cohort."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning

if TYPE_CHECKING:
    import pandas as pd


class IngestResult(NoticeField):
    """Result of ingesting a table into an AnnData cohort.

    Attributes:
        anndata_path: Absolute path to the written ``.h5ad`` cohort.
        sidecar_path: Its ``.json`` sidecar (sources, tool, settings); null when a
            file of that name that is not a sidecar was left alone.
        n_subjects: Number of observations (patients/visits).
        numeric_features: Column names placed in the feature matrix ``X``.
        categorical_features: Non-numeric column names (kept in ``.obs``).
        _render: Mandatory display instructions for this result.
    """

    anndata_path: str
    sidecar_path: str | None
    n_subjects: int
    numeric_features: list[str]
    categorical_features: list[str]
    _render: str


def _numbers_from_text(frame: pd.DataFrame, keep: set[str]) -> pd.DataFrame:
    """Columns whose every value is a number written as text become numeric.

    JSON and ``Key: value`` files often hold ``"180.0"``; without this they would
    land in ``.obs`` as text. ``'--`` and ``--`` (how GDC and similar exports write
    a missing value) count as missing. The id and session columns, and any column
    with a leading-zero value such as ``"007"``, stay as they are.
    """
    import pandas as pd

    for col in frame.columns:
        if col in keep or frame[col].dtype != object:
            continue
        text = frame[col].dropna().astype(str).str.strip()
        text = text[~text.isin(_MISSING_TOKENS)]
        if text.empty or text.str.match(r"^-?0\d").any():
            continue
        numbers = cast("pd.Series", pd.to_numeric(text, errors="coerce"))
        if bool(numbers.notna().all()):
            cleaned = frame[col].where(~frame[col].astype(str).str.strip().isin(_MISSING_TOKENS))
            frame[col] = pd.to_numeric(cleaned, errors="coerce")
    return frame


# How some exports write a missing value; treated as missing when a column is numeric.
_MISSING_TOKENS = frozenset({"'--", "--"})


def ingest_table(
    table_path: Path,
    output_dir: Path | None = None,
    index_col: str | None = None,
    header_row: int = 0,
    session_col: str | None = None,
    sheet: str | None = None,
    record_path: str | None = None,
    format: str = "auto",
) -> IngestResult:
    """Load a clinical or biomarker table (CSV, Excel, JSON) as a cohort (.h5ad) to filter.

    For building a cohort from one table: read it, then select subjects with
    ``define_cohort``. To merge, combine, reshape or pivot tables, or compute new
    columns first, use ``transform_table`` and ingest its CSV.

    Reads CSV/TSV/XLSX/XLS, JSON (a list or object of records), JSON Lines,
    ``Key: value`` files, tab-separated files with leading ``#`` lines (e.g. MAF),
    each optionally gzipped, the same readers as ``transform_table``.

    Patients (or patient-visits) become observations; numeric columns become the
    feature matrix and every column is retained for grouping and analysis.

    Args:
        table_path: Absolute path to the input table (any format above).
        output_dir: Optional; leave it out. Folder for the ``<table name>.h5ad``,
            by default ``results/medmcp/cohort/`` in the workspace. A folder given
            is used as it is.
        index_col: Optional column to use as the subject identifier/index.
        header_row: Zero-based row holding the column names (default 0; use when a
            sheet has a title row above the header).
        session_col: Optional session/timepoint column for longitudinal data;
            observations are then keyed by subject and session.
        sheet: Excel sheet name (default: the first sheet). The dataset's table
            inventory names a workbook's sheets.
        record_path: For JSON, the dotted key holding the records (e.g.
            ``"training"``) when the file is not itself a list of records.
        format: ``auto`` (from the file name) or a reader name, as in
            ``transform_table``.

    Returns:
        An :class:`IngestResult` describing the written cohort.
    """
    check_output_inside(output_dir, "output_dir")
    from medmcp_cohort.engine.drafts import refuse_draft

    # A DRAFT review is not a selection or a data table: refuse it with the
    # confirm_selection call instead of reading it.
    refuse_draft([table_path], what="ingest_table")
    from medmcp_cohort.engine.index_upkeep import check_manifest_index

    unchecked = check_manifest_index([table_path], what="ingest_table")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import dataframe_to_anndata, save_anndata
    from medmcp_cohort.engine.transform import read_one

    path = Path(table_path)
    if not path.is_file():
        raise FileNotFoundError(f"table not found: {path}")
    frame, _how = read_one(
        path, fmt=format, header_row=header_row, sheet=sheet, record_path=record_path
    )
    frame.columns = [str(c) for c in frame.columns]
    frame = _numbers_from_text(frame, keep={c for c in (index_col, session_col) if c})
    adata = dataframe_to_anndata(frame, index_col=index_col, session_col=session_col)
    dest = save_anndata(
        adata, _files.output_path(_files.stem(path), ".h5ad", output_dir=output_dir)
    )
    sidecar = _files.sidecar(
        dest,
        tool="ingest_table",
        sources=[path],
        parameters={
            "index_col": index_col,
            "header_row": header_row,
            "session_col": session_col,
            "sheet": sheet,
            "record_path": record_path,
            "format": format,
        },
    )

    numeric = [str(name) for name in adata.var_names]
    categorical = [col for col in map(str, adata.obs.columns) if col not in numeric]
    reply = IngestResult(
        anndata_path=str(dest),
        sidecar_path=sidecar,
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
    warning = data_folder_warning(output_dir, [table_path])
    announce(reply, " ".join(part for part in (unchecked, warning) if part))
    return reply
