"""Construct and persist the canonical AnnData cohort object.

The stack builds the AnnData container directly from pandas. Layout convention
used throughout the stack:

- ``.obs`` holds **every** input column at its original dtype — the source of
  truth for filtering, merging and the exported CSV.
- ``X`` holds the numeric subset as a float matrix (the AnnData feature space).
- ``.var`` is indexed by the numeric feature names.

Patients (or patient-visits) are observations. The object is serialised to
``.h5ad`` so it can be passed between stateless tool calls and replayed.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from medmcp_cohort.engine.workbook import EXCEL_SUFFIXES, excel_kind, read_workbook

_TSV_SUFFIXES = {".tsv", ".tab"}
# A number written with a decimal comma (European exports): 28,09 or -3,5.
_DECIMAL_COMMA = r"^[+-]?\d+,\d+$"


def _decimal_commas_to_numbers(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn text columns whose every value is a decimal-comma number into numbers."""
    for column in frame.columns:
        series = frame[column]
        if series.dtype != object:
            continue
        text = series.dropna().astype(str).str.strip()
        if text.empty:
            continue
        is_comma = text.str.match(_DECIMAL_COMMA)
        is_plain = text.str.match(r"^[+-]?\d+$")
        if bool(is_comma.any()) and bool((is_comma | is_plain).all()):
            dotted = [
                None if pd.isna(v) else str(v).strip().replace(",", ".") for v in series.tolist()
            ]
            numbers = pd.to_numeric(pd.Series(dotted, index=series.index), errors="coerce")
            frame[column] = pd.Series(numbers, index=series.index, dtype="float64")
    return frame


def _cell_text(value: object) -> object:
    """A spreadsheet cell as a CSV export would write it; missing stays missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
        return np.nan
    if isinstance(value, datetime.datetime):
        midnight = value.time() == datetime.time(0)
        return value.date().isoformat() if midnight else value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _workbook_like_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Spreadsheet columns the cohort file can store, as in the CSV path.

    Excel hands back typed cells: date columns (which ``.h5ad`` cannot store)
    and columns mixing numbers and text (``1.5`` next to ``<1``, which it cannot
    store either). Those become text the way a CSV export writes them
    (``1960-01-01``, ``1.5``, ``<1``); number and text columns are unchanged.
    """
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            frame[column] = pd.Series(
                [_cell_text(v) for v in series.tolist()], index=series.index, dtype=object
            )
        elif series.dtype == object:
            kinds = {type(v) for v in series.dropna().tolist()}
            if kinds and kinds <= {int, float}:
                frame[column] = pd.to_numeric(series)
            elif len(kinds) > 1 or (kinds and not kinds <= {str}):
                frame[column] = pd.Series(
                    [_cell_text(v) for v in series.tolist()], index=series.index, dtype=object
                )
    return frame


def read_table(
    table_path: str | Path, *, header_row: int = 0, sheet: str | None = None
) -> pd.DataFrame:
    """Read a clinical/biomarker table into a DataFrame.

    Real-world tables vary: a header may sit below a merged title row, and files
    arrive as CSV, TSV, or Excel. Pass ``header_row`` to select the header line
    rather than assuming the first row.

    An Excel-named file is read by what its bytes hold (see
    :mod:`medmcp_cohort.engine.workbook`): ``.xlsx`` with openpyxl, legacy
    ``.xls`` with xlrd, an HTML page or a CSV saved as ``.xls`` as its table.
    The first sheet is read unless ``sheet`` names another; how the file was
    read is listed in ``frame.attrs["read_notes"]``.

    Args:
        table_path: Path to a ``.csv``, ``.tsv``/``.tab``, or ``.xlsx``/``.xls`` file.
        header_row: Zero-based row index holding the column names (default 0).
        sheet: Excel sheet name (default: the first sheet). Ignored for text files.

    Returns:
        The parsed table as a pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the format is not supported, the workbook is encrypted or
            damaged, the sheet does not exist, or the first of several sheets
            holds no table.
    """
    path = Path(table_path)
    if not path.is_file():
        raise FileNotFoundError(f"table not found: {path}")
    suffix = path.suffix.lower()
    notes: list[str] = []
    if suffix in EXCEL_SUFFIXES:
        kind = excel_kind(path)
        if kind != "text":
            book = read_workbook(path, kind=kind, sheet=sheet, header=header_row)
            frame = book.frame
            if sheet is None and len(book.sheets) > 1 and (len(frame) < 1 or frame.shape[1] < 2):
                raise ValueError(
                    f"the first sheet of {path.name}, {book.sheet!r}, holds no table (a note "
                    f"or a cover page); the workbook's sheets: {book.sheets}. Pass "
                    "sheet='<name>' to read the one with the data."
                )
            if len(book.sheets) > 1:
                book.notes.append(
                    f"sheet {book.sheet!r} of {len(book.sheets)} ({', '.join(book.sheets)}) "
                    "was read; pass sheet='<name>' for another"
                )
            frame = _decimal_commas_to_numbers(_workbook_like_csv(frame))
            frame.attrs["read_notes"] = book.notes
            return frame
        notes.append(f"{path.name} is a text table with an Excel name; read as CSV")
        suffix = ".csv"
    if suffix in _TSV_SUFFIXES:
        return pd.read_csv(path, sep="\t", header=header_row)
    if suffix == ".csv":
        # sep=None sniffs the delimiter: European exports use ";" with decimal commas.
        frame = pd.read_csv(
            path, header=header_row, sep=None, engine="python", encoding="utf-8-sig"
        )
        frame = _decimal_commas_to_numbers(frame)
        frame.attrs["read_notes"] = notes
        return frame
    raise ValueError(
        f"unsupported table format {suffix!r}; expected .csv, .tsv, .tab, .xlsx, or .xls"
    )


def save_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to CSV, creating parent directories.

    Args:
        df: The table to write.
        path: Destination ``.csv`` path.

    Returns:
        The resolved destination path.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return dest


def dataframe_to_anndata(
    df: pd.DataFrame, *, index_col: str | None = None, session_col: str | None = None
) -> ad.AnnData:
    """Build an AnnData cohort (patients/visits = observations) from a table.

    Args:
        df: The clinical/biomarker table. One row per patient (or patient-visit).
        index_col: Optional column to use as the observation index (subject id).
            If omitted, the existing DataFrame index is used and named
            ``subject_id`` if unnamed (``row`` when the table has its own
            ``subject_id`` column, e.g. a ``select_series`` manifest).
        session_col: Optional session/timepoint column for **longitudinal** data.
            Requires ``index_col``; observations are keyed by ``"subject|session"``
            and both columns are kept in ``.obs``. The column names are recorded in
            ``.uns`` (``subject_col``/``session_col``) for downstream merges.

    Returns:
        An AnnData with all columns in ``.obs`` and the numeric subset in ``X``.

    Raises:
        KeyError: If ``index_col``/``session_col`` is given but absent.
        ValueError: If ``session_col`` is given without ``index_col``.
    """
    frame = df.copy()
    frame.columns = frame.columns.astype(str)
    if session_col is not None:
        if index_col is None:
            raise ValueError("session_col requires index_col (the subject column)")
        for col in (index_col, session_col):
            if col not in frame.columns:
                raise KeyError(f"column {col!r} not in columns: {list(frame.columns)}")
        composite = frame[index_col].astype(str) + "|" + frame[session_col].astype(str)
        frame.index = pd.Index(composite.to_numpy(), name="subject_session")
    elif index_col is not None:
        if index_col not in frame.columns:
            raise KeyError(f"index_col {index_col!r} not in columns: {list(frame.columns)}")
        frame = frame.set_index(index_col)
    frame.index = frame.index.astype(str)
    if not frame.index.name:
        # A table with its own subject_id column (a select_series manifest, one row
        # per series) keeps it as a column; the row index then gets another name,
        # since anndata refuses an index named like a column with other values.
        frame.index.name = "subject_id" if "subject_id" not in frame.columns else "row"
    if (
        frame.index.name in frame.columns
        and not (frame[frame.index.name].astype(str).to_numpy() == frame.index.to_numpy()).all()
    ):
        frame.index.name = f"{frame.index.name}_index"

    numeric = frame.select_dtypes(include="number")
    x = numeric.to_numpy(dtype=float) if numeric.shape[1] else np.empty((frame.shape[0], 0))
    var = pd.DataFrame(index=pd.Index(numeric.columns.astype(str), name="feature"))
    adata = ad.AnnData(X=x, obs=frame, var=var)
    if session_col is not None:
        adata.uns["subject_col"] = index_col
        adata.uns["session_col"] = session_col
    return adata


def save_anndata(adata: ad.AnnData, path: str | Path) -> Path:
    """Write an AnnData cohort to ``.h5ad``, creating parent directories.

    Args:
        adata: The cohort object.
        path: Destination ``.h5ad`` path.

    Returns:
        The resolved destination path.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(dest)
    return dest


def load_anndata(path: str | Path) -> ad.AnnData:
    """Read an AnnData cohort from a ``.h5ad`` file.

    Args:
        path: Path to the ``.h5ad`` file.

    Returns:
        The loaded AnnData cohort.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"AnnData file not found: {src}")
    return ad.read_h5ad(src)
