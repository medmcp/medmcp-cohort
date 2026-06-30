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
_EXCEL_SUFFIXES = {".xlsx", ".xls"}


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
        return pd.read_csv(path, header=header_row)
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


def dataframe_to_anndata(df: pd.DataFrame, *, index_col: str | None = None) -> ad.AnnData:
    """Build an AnnData cohort (patients = observations) from a table.

    Args:
        df: The clinical/biomarker table. One row per patient (or visit).
        index_col: Optional column to use as the observation index (subject id).
            If omitted, the existing DataFrame index is used and named
            ``subject_id`` if unnamed.

    Returns:
        An AnnData with all columns in ``.obs`` and the numeric subset in ``X``.

    Raises:
        KeyError: If ``index_col`` is given but absent from the table.
    """
    frame = df.copy()
    if index_col is not None:
        if index_col not in frame.columns:
            raise KeyError(f"index_col {index_col!r} not in columns: {list(frame.columns)}")
        frame = frame.set_index(index_col)
    frame.index = frame.index.astype(str)
    if not frame.index.name:
        frame.index.name = "subject_id"
    frame.columns = frame.columns.astype(str)

    numeric = frame.select_dtypes(include="number")
    x = numeric.to_numpy(dtype=float) if numeric.shape[1] else np.empty((frame.shape[0], 0))
    var = pd.DataFrame(index=pd.Index(numeric.columns.astype(str), name="feature"))
    return ad.AnnData(X=x, obs=frame, var=var)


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
