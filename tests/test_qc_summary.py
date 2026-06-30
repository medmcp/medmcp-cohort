"""Tests for qc_report and summarize_cohort."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.qc import qc_report
from medmcp_cohort.tools.summarize import summarize_cohort


def _cohort(tmp_path: Path) -> str:
    """A small cohort with a missing value, an ordinal score, and a skewed feature."""
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "subject_id": list(range(1, 41)),
            "age": rng.integers(20, 65, 40),
            "sex": rng.choice(["F", "M"], 40),
            "edss": np.clip(np.round(rng.uniform(0, 6, 40) * 2) / 2, 0, 10),  # ordinal
            "lesion_volume_ml": rng.gamma(2.0, 3.0, 40),  # right-skewed
        }
    )
    frame.loc[0, "edss"] = np.nan  # one missing value
    csv = tmp_path / "cohort.csv"
    frame.to_csv(csv, index=False)
    return ingest_table(csv, tmp_path / "w", index_col="subject_id")["anndata_path"]


def test_qc_report_flags_missing_and_advisories(tmp_path: Path) -> None:
    """QC surfaces the missing value and ordinal/skew advisories."""
    result = qc_report(Path(_cohort(tmp_path)), tmp_path / "out")
    assert result["n_subjects"] == 40
    assert "edss" in result["variables_with_missing"]
    assert "edss" in result["advisories"]  # ordinal
    assert "lesion_volume_ml" in result["advisories"]  # skewed
    assert Path(result["report_path"]).is_file()


def test_summarize_cohort_writes_table_one(tmp_path: Path) -> None:
    """Table 1 is produced as CSV + Markdown with a non-empty preview."""
    result = summarize_cohort(Path(_cohort(tmp_path)), tmp_path / "out")
    assert result["n_subjects"] == 40
    assert Path(result["csv_path"]).is_file()
    assert Path(result["markdown_path"]).is_file()
    assert "n" in result["preview"].lower()


def test_summarize_cohort_grouped(tmp_path: Path) -> None:
    """Stratifying by a categorical adds per-group columns."""
    result = summarize_cohort(Path(_cohort(tmp_path)), tmp_path / "out", groupby="sex")
    assert result["groupby"] == "sex"
    assert Path(result["csv_path"]).is_file()
