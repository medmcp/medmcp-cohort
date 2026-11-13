"""Construct and persist the canonical AnnData cohort object.

ehrapy 0.14 removed its CSV/DataFrame readers, so this stack builds the AnnData
container directly from pandas. Layout convention used throughout the stack:

- ``.obs`` holds **every** input column at its original dtype — the source of
  truth for grouping, filtering, Table 1, and association tests.
- ``X`` holds the numeric subset as a float matrix — the feature space the
  ehrapy/scanpy tools (QC, PCA, neighbours, clustering) operate on.
- ``.var`` is indexed by the numeric feature names.

Patients (or patient-visits) are observations. The object is serialised to
``.h5ad`` so it can be passed between stateless tool calls and replayed.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

_TSV_SUFFIXES = {".tsv", ".tab"}
# A number written with a decimal comma (European exports): 28,09 or -3,5.
_DECIMAL_COMMA = r"^[+-]?\d+,\d+$"
_EXCEL_SUFFIXES = {".xlsx", ".xls"}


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


def read_table(table_path: str | Path, *, header_row: int = 0) -> pd.DataFrame:
    """Read a clinical/biomarker table into a DataFrame.

    Real-world tables vary: a header may sit below a merged title row, and files
    arrive as CSV, TSV, or Excel. Pass ``header_row`` to select the header line
    rather than assuming the first row.

    Args:
        table_path: Path to a ``.csv``, ``.tsv``/``.tab``, or ``.xlsx``/``.xls`` file.
        header_row: Zero-based row index holding the column names (default 0).

    Returns:
        The parsed table as a pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not a supported format.
    """
    path = Path(table_path)
    if not path.is_file():
        raise FileNotFoundError(f"table not found: {path}")
    suffix = path.suffix.lower()
    if suffix in _EXCEL_SUFFIXES:
        return pd.read_excel(path, header=header_row)
    if suffix in _TSV_SUFFIXES:
        return pd.read_csv(path, sep="\t", header=header_row)
    if suffix == ".csv":
        # sep=None sniffs the delimiter: European exports use ";" with decimal commas.
        frame = pd.read_csv(
            path, header=header_row, sep=None, engine="python", encoding="utf-8-sig"
        )
        return _decimal_commas_to_numbers(frame)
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
            ``subject_id`` if unnamed.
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
        frame.index.name = "subject_id"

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
