"""Tests for compare_groups (stratify + between-group test)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from medmcp_cohort.tools.compare import compare_groups
from medmcp_cohort.tools.ingest import ingest_table


def _cohort(tmp_path: Path) -> str:
    rng = np.random.default_rng(9)
    n = 90
    vol = rng.gamma(2.0, 3.0, n)
    # EDSS rises with volume so high vs low lesion load should differ.
    edss = np.clip(np.round(0.2 * vol + rng.normal(0, 1, n)), 0, 9)
    frame = pd.DataFrame(
        {
            "subject_id": range(1, n + 1),
            "sex": rng.choice(["F", "M"], n),
            "edss": edss.astype(float),
            "lesion_volume_ml": vol,
        }
    )
    csv = tmp_path / "c.csv"
    frame.to_csv(csv, index=False)
    return ingest_table(csv, tmp_path / "w", index_col="subject_id")["anndata_path"]


def test_stratify_numeric_biomarker_into_bins(tmp_path: Path) -> None:
    """Binning lesion load into tertiles and comparing EDSS detects the planted effect."""
    h5ad = _cohort(tmp_path)
    result = compare_groups(
        Path(h5ad), output_dir=tmp_path / "out", value="edss", group="lesion_volume_ml", n_bins=3
    )
    assert len(result["group_sizes"]) == 3
    assert result["method"] == "kruskal"  # auto, >2 groups, numeric value
    assert result["p_value"] < 0.05
    assert Path(result["summary_path"]).is_file()


def test_two_group_default_is_mannwhitney(tmp_path: Path) -> None:
    """A 2-level categorical group uses Mann-Whitney by default for a numeric value."""
    h5ad = _cohort(tmp_path)
    result = compare_groups(Path(h5ad), output_dir=tmp_path / "out", value="edss", group="sex")
    assert result["method"] == "mannwhitney"
    assert set(result["group_sizes"]) == {"F", "M"}


def test_categorical_value_uses_chi2(tmp_path: Path) -> None:
    """Comparing a categorical value across groups uses chi-square."""
    h5ad = _cohort(tmp_path)
    result = compare_groups(
        Path(h5ad), output_dir=tmp_path / "out", value="sex", group="lesion_volume_ml", n_bins=2
    )
    assert result["method"] == "chi2"


def test_explicit_parametric_test_carries_advisory(tmp_path: Path) -> None:
    """Choosing a t-test on ordinal EDSS yields a non-binding advisory."""
    h5ad = _cohort(tmp_path)
    result = compare_groups(
        Path(h5ad), output_dir=tmp_path / "out", value="edss", group="sex", method="ttest"
    )
    assert result["method"] == "ttest"
    assert "non-parametric" in result["advisory"]
