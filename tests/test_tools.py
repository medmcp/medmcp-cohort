"""Tests for the cohort-analysis tools.

Pattern for testing MCP tools: call the plain Python function directly. No MCP
server or subprocess needed — tools are just annotated functions. A small
synthetic cohort is used so the suite needs no network or downloaded datasets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.stats import correlate


def _write_cohort(tmp_path: Path) -> Path:
    """Write a synthetic MS-like cohort CSV with EDSS correlated to lesion volume."""
    rng = np.random.default_rng(0)
    n = 60
    lesion_volume = rng.gamma(shape=2.0, scale=3.0, size=n)  # right-skewed, like real data
    edss = np.clip(np.round((1.5 + 0.25 * lesion_volume + rng.normal(0, 1.0, n)) * 2) / 2, 0, 10)
    frame = pd.DataFrame(
        {
            "subject_id": [f"sub-{i:03d}" for i in range(n)],
            "age": rng.integers(20, 65, n),
            "sex": rng.choice(["F", "M"], n),
            "edss": edss,
            "lesion_volume_ml": lesion_volume,
        }
    )
    csv = tmp_path / "cohort.csv"
    frame.to_csv(csv, index=False)
    return csv


def test_ingest_table_builds_anndata(tmp_path: Path) -> None:
    """Ingestion writes an .h5ad, splits numeric vs categorical, and confines output."""
    csv = _write_cohort(tmp_path)
    out = tmp_path / "work"
    result = ingest_table(csv, out, index_col="subject_id")

    assert result["n_subjects"] == 60
    assert "lesion_volume_ml" in result["numeric_features"]
    assert "edss" in result["numeric_features"]
    assert "sex" in result["categorical_features"]
    written = Path(result["anndata_path"])
    assert written.is_file()
    assert out in written.parents, "output must stay within output_dir"


def test_correlate_recovers_known_association(tmp_path: Path) -> None:
    """A positive EDSS/lesion-volume relationship is recovered with a tight p-value."""
    csv = _write_cohort(tmp_path)
    h5ad = ingest_table(csv, tmp_path / "work", index_col="subject_id")["anndata_path"]

    result = correlate(Path(h5ad), x="lesion_volume_ml", y="edss", method="spearman")

    assert result["method"] == "spearman"
    assert result["n"] == 60
    assert result["r"] > 0.3
    assert result["p_value"] < 0.05
    assert len(result["ci95"]) == 2


def test_correlate_pearson_advises_spearman_for_ordinal(tmp_path: Path) -> None:
    """Choosing Pearson on the ordinal EDSS yields a non-binding Spearman advisory."""
    csv = _write_cohort(tmp_path)
    h5ad = ingest_table(csv, tmp_path / "work", index_col="subject_id")["anndata_path"]

    result = correlate(Path(h5ad), x="lesion_volume_ml", y="edss", method="pearson")

    assert "Spearman" in result["advisory"]


def test_correlate_partial_adjusts_for_covariate(tmp_path: Path) -> None:
    """Passing covariates computes a partial correlation and records them."""
    csv = _write_cohort(tmp_path)
    h5ad = ingest_table(csv, tmp_path / "work", index_col="subject_id")["anndata_path"]

    result = correlate(
        Path(h5ad), x="lesion_volume_ml", y="edss", method="spearman", covariates=["age"]
    )

    assert result["covariates"] == ["age"]


def test_correlate_missing_variable_raises(tmp_path: Path) -> None:
    """Referencing an unknown variable is an explicit error, not a silent NaN."""
    csv = _write_cohort(tmp_path)
    h5ad = ingest_table(csv, tmp_path / "work", index_col="subject_id")["anndata_path"]

    with pytest.raises(KeyError):
        correlate(Path(h5ad), x="lesion_volume_ml", y="does_not_exist")
