"""Tests for the plot tool (headless seaborn rendering)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.plots import plot


def _cohort(tmp_path: Path) -> str:
    rng = np.random.default_rng(7)
    n = 40
    vol = rng.gamma(2.0, 3.0, n)
    frame = pd.DataFrame(
        {
            "subject_id": range(1, n + 1),
            "sex": rng.choice(["F", "M"], n),
            "edss": np.clip(np.round((1.0 + 0.2 * vol + rng.normal(0, 1, n)) * 2) / 2, 0, 10),
            "lesion_volume_ml": vol,
        }
    )
    csv = tmp_path / "c.csv"
    frame.to_csv(csv, index=False)
    return ingest_table(csv, tmp_path / "w", index_col="subject_id")["anndata_path"]


def test_scatter_writes_png(tmp_path: Path) -> None:
    """A scatter plot is written and has plotted points."""
    h5ad = _cohort(tmp_path)
    result = plot(
        Path(h5ad), output_dir=tmp_path / "out", kind="scatter", x="lesion_volume_ml", y="edss"
    )
    assert result["kind"] == "scatter"
    assert result["n"] == 40
    png = Path(result["figure_path"])
    assert png.is_file() and png.stat().st_size > 0
    assert tmp_path / "out" in png.parents  # output confinement


def test_box_by_group(tmp_path: Path) -> None:
    """A box plot of a numeric variable by a categorical group renders."""
    h5ad = _cohort(tmp_path)
    result = plot(Path(h5ad), output_dir=tmp_path / "out", kind="box", x="sex", y="edss")
    assert Path(result["figure_path"]).is_file()


def test_hist_distribution(tmp_path: Path) -> None:
    """A histogram of a single numeric variable renders."""
    h5ad = _cohort(tmp_path)
    result = plot(
        Path(h5ad), output_dir=tmp_path / "out", kind="hist", x="lesion_volume_ml", log_x=True
    )
    assert Path(result["figure_path"]).is_file()


def test_scatter_requires_y(tmp_path: Path) -> None:
    """Scatter without y is an explicit error."""
    h5ad = _cohort(tmp_path)
    with pytest.raises(ValueError, match="requires both x and y"):
        plot(Path(h5ad), output_dir=tmp_path / "out", kind="scatter", x="lesion_volume_ml")
