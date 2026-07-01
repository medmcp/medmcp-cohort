"""Tests for the impute tool."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from medmcp_cohort.engine import load_anndata
from medmcp_cohort.tools.impute import impute
from medmcp_cohort.tools.ingest import ingest_table


def _n_missing(h5ad_path: str, column: str) -> int:
    """Number of missing values in a numeric column of a written cohort."""
    obs = cast("pd.DataFrame", load_anndata(h5ad_path).obs)
    series = cast("pd.Series", pd.to_numeric(obs[column], errors="coerce"))
    return int(series.isna().sum())


def _cohort_with_gaps(tmp_path: Path) -> str:
    rng = np.random.default_rng(21)
    n = 50
    age = rng.integers(20, 60, n).astype(float)
    edss = rng.uniform(0, 6, n)
    age[:5] = np.nan  # 5 missing ages
    edss[5:8] = np.nan  # 3 missing EDSS
    frame = pd.DataFrame({"subject_id": range(1, n + 1), "age": age, "edss": edss})
    csv = tmp_path / "c.csv"
    frame.to_csv(csv, index=False)
    return ingest_table(csv, tmp_path / "w", index_col="subject_id")["anndata_path"]


def test_median_impute_fills_all_gaps(tmp_path: Path) -> None:
    """Median imputation fills every missing numeric value and reports the counts."""
    h5ad = _cohort_with_gaps(tmp_path)
    result = impute(Path(h5ad), tmp_path / "out", method="median")
    assert result["filled"]["age"] == 5
    assert result["filled"]["edss"] == 3
    assert result["total_filled"] == 8
    assert _n_missing(result["anndata_path"], "age") == 0
    assert _n_missing(result["anndata_path"], "edss") == 0


def test_impute_only_named_variable(tmp_path: Path) -> None:
    """Restricting to one variable leaves the others untouched."""
    h5ad = _cohort_with_gaps(tmp_path)
    result = impute(Path(h5ad), tmp_path / "out", method="mean", variables=["age"])
    assert set(result["filled"]) == {"age"}
    assert _n_missing(result["anndata_path"], "edss") == 3  # edss left with its gaps


def test_knn_impute_runs(tmp_path: Path) -> None:
    """KNN imputation also fills the gaps."""
    h5ad = _cohort_with_gaps(tmp_path)
    result = impute(Path(h5ad), tmp_path / "out", method="knn")
    assert result["total_filled"] == 8
