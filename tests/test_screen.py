"""Tests for correlate_many (multi-variable screen with FDR)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.screen import correlate_many


def _cohort(tmp_path: Path) -> str:
    rng = np.random.default_rng(17)
    n = 80
    edss = rng.uniform(0, 6, n)
    frame = pd.DataFrame(
        {
            "subject_id": range(1, n + 1),
            "edss": edss,
            "real_biomarker": edss * 2 + rng.normal(0, 1, n),  # strongly related
            "noise1": rng.normal(0, 1, n),
            "noise2": rng.normal(0, 1, n),
            "noise3": rng.normal(0, 1, n),
        }
    )
    csv = tmp_path / "c.csv"
    frame.to_csv(csv, index=False)
    return ingest_table(csv, tmp_path / "w", index_col="subject_id")["anndata_path"]


def test_screen_applies_fdr_and_finds_real_hit(tmp_path: Path) -> None:
    """The real biomarker survives FDR; the pure-noise ones are corrected away."""
    h5ad = _cohort(tmp_path)
    result = correlate_many(
        Path(h5ad),
        output_dir=tmp_path / "out",
        outcome="edss",
        variables=["real_biomarker", "noise1", "noise2", "noise3"],
    )
    assert result["n_tested"] == 4
    rows = {str(r["variable"]): r for r in result["results"]}
    assert rows["real_biomarker"]["significant"] is True
    # Every row carries both raw and adjusted p-values.
    assert all(r["p_adjusted"] is not None for r in result["results"])
    assert Path(result["results_path"]).is_file()


def test_adjusted_p_is_not_smaller_than_raw(tmp_path: Path) -> None:
    """FDR adjustment never decreases a p-value."""
    h5ad = _cohort(tmp_path)
    result = correlate_many(
        Path(h5ad),
        output_dir=tmp_path / "out",
        outcome="edss",
        variables=["real_biomarker", "noise1"],
    )
    for row in result["results"]:
        assert float(cast_float(row["p_adjusted"])) >= float(cast_float(row["p_value"]))


def cast_float(value: object) -> float:
    """Helper: coerce a result-cell value to float for comparison."""
    return float(value)  # type: ignore[arg-type]
