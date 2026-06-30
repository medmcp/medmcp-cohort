"""Tests for the regress tool (OLS, ordinal, logistic, mixedlm)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.regression import regress


def _cohort(tmp_path: Path, *, longitudinal: bool = False) -> str:
    rng = np.random.default_rng(5)
    n = 90
    vol = rng.gamma(2.0, 3.0, n)
    age = rng.integers(20, 60, n)
    sex = rng.choice(["F", "M"], n)
    # EDSS driven by volume + age so coefficients are recoverable.
    edss = np.clip(np.round(0.15 * vol + 0.03 * age + rng.normal(0, 1, n)), 0, 9)
    frame = pd.DataFrame(
        {
            "subject_id": range(1, n + 1),
            "Age": age,
            "Sex": sex,
            "EDSS": edss.astype(float),
            "vol": vol,
        }
    )
    if longitudinal:
        frame["visit"] = rng.choice(["T1", "T2"], n)
        csv = tmp_path / "c.csv"
        frame.to_csv(csv, index=False)
        return ingest_table(csv, tmp_path / "w", index_col="subject_id", session_col="visit")[
            "anndata_path"
        ]
    csv = tmp_path / "c.csv"
    frame.to_csv(csv, index=False)
    return ingest_table(csv, tmp_path / "w", index_col="subject_id")["anndata_path"]


def test_ols_recovers_predictors_and_encodes_categorical(tmp_path: Path) -> None:
    """OLS reports a coefficient per predictor; the categorical Sex is encoded."""
    h5ad = _cohort(tmp_path)
    result = regress(Path(h5ad), tmp_path / "out", outcome="EDSS", predictors=["vol", "Age", "Sex"])
    assert result["model"] == "ols"
    assert result["n"] == 90
    terms = {str(row["term"]) for row in result["coefficients"]}
    assert "vol" in terms and any("Sex" in t for t in terms)
    vol = next(r for r in result["coefficients"] if r["term"] == "vol")
    assert float(cast("float", vol["coef"])) > 0  # positive volume->EDSS effect planted
    assert Path(result["coefficients_path"]).is_file()


def test_ordinal_model_for_edss(tmp_path: Path) -> None:
    """Ordinal regression fits EDSS and reports predictor coefficients (no cutpoints)."""
    h5ad = _cohort(tmp_path)
    result = regress(
        Path(h5ad), tmp_path / "out", outcome="EDSS", predictors=["vol", "Age"], model="ordinal"
    )
    assert result["model"] == "ordinal"
    terms = {str(row["term"]) for row in result["coefficients"]}
    assert terms == {"vol", "Age"}  # threshold cutpoints excluded


def test_logistic_binary_outcome(tmp_path: Path) -> None:
    """Logistic regression maps a 2-level outcome and fits."""
    h5ad = _cohort(tmp_path)
    result = regress(
        Path(h5ad), tmp_path / "out", outcome="Sex", predictors=["vol", "Age"], model="logistic"
    )
    assert result["model"] == "logistic"
    assert result["n"] == 90


def test_mixedlm_longitudinal(tmp_path: Path) -> None:
    """Mixed-effects model fits with a subject grouping for repeated measures."""
    h5ad = _cohort(tmp_path, longitudinal=True)
    result = regress(
        Path(h5ad),
        tmp_path / "out",
        outcome="EDSS",
        predictors=["vol", "Age"],
        model="mixedlm",
        groups="subject_id",
    )
    assert result["model"] == "mixedlm"
    terms = {str(row["term"]) for row in result["coefficients"]}
    assert "vol" in terms
