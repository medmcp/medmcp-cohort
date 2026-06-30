"""Tests for the survival tool (Kaplan-Meier + Cox)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.survival import survival


def _cohort(tmp_path: Path) -> str:
    rng = np.random.default_rng(13)
    n = 120
    high_risk = rng.integers(0, 2, n)
    # higher-risk subjects fail sooner; everyone has an event indicator.
    time = rng.exponential(np.where(high_risk == 1, 4.0, 10.0))
    event = rng.integers(0, 2, n)
    frame = pd.DataFrame(
        {
            "subject_id": range(1, n + 1),
            "time": time,
            "event": event,
            "risk_group": np.where(high_risk == 1, "high", "low"),
            "age": rng.integers(20, 60, n),
        }
    )
    csv = tmp_path / "c.csv"
    frame.to_csv(csv, index=False)
    return ingest_table(csv, tmp_path / "w", index_col="subject_id")["anndata_path"]


def test_km_overall_reports_median(tmp_path: Path) -> None:
    """Overall Kaplan-Meier reports a single group with a median survival."""
    h5ad = _cohort(tmp_path)
    result = survival(Path(h5ad), tmp_path / "out", duration="time", event="event", model="km")
    assert result["model"] == "km"
    assert len(result["summary"]) == 1
    assert result["logrank_p"] is None
    assert Path(result["summary_path"]).is_file()


def test_km_grouped_runs_logrank(tmp_path: Path) -> None:
    """Stratified KM yields per-group medians and a log-rank p-value."""
    h5ad = _cohort(tmp_path)
    result = survival(
        Path(h5ad),
        tmp_path / "out",
        duration="time",
        event="event",
        model="km",
        groups="risk_group",
    )
    groups = {str(row["group"]) for row in result["summary"]}
    assert groups == {"high", "low"}
    assert result["logrank_p"] is not None


def test_cox_reports_hazard_ratios(tmp_path: Path) -> None:
    """Cox reports a hazard ratio per covariate."""
    h5ad = _cohort(tmp_path)
    result = survival(
        Path(h5ad),
        tmp_path / "out",
        duration="time",
        event="event",
        model="cox",
        covariates=["age", "risk_group"],
    )
    assert result["model"] == "cox"
    covariates = {str(row["covariate"]) for row in result["summary"]}
    assert "age" in covariates
    assert all("hazard_ratio" in row for row in result["summary"])
