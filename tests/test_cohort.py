"""Tests for define_cohort — the inclusion/exclusion filtering tool."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from medmcp_cohort.tools.cohort import define_cohort
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.stats import correlate


def _cohort(tmp_path: Path) -> str:
    rng = np.random.default_rng(11)
    n = 60
    frame = pd.DataFrame(
        {
            "subject_id": range(1, n + 1),
            "Age": rng.integers(20, 60, n),
            "Sex": rng.choice(["F", "M"], n),
            "EDSS": np.clip(np.round(rng.uniform(0, 6, n) * 2) / 2, 0, 10),
            "lesion_volume_ml": rng.gamma(2.0, 3.0, n),
        }
    )
    csv = tmp_path / "c.csv"
    frame.to_csv(csv, index=False)
    return ingest_table(csv, tmp_path / "w", index_col="subject_id")["anndata_path"]


def test_define_cohort_filters_and_reports_flow(tmp_path: Path) -> None:
    """Females aged 40-50 are selected, with a per-criterion flow (the user's query)."""
    h5ad = _cohort(tmp_path)
    result = define_cohort(
        Path(h5ad),
        output_dir=tmp_path / "out",
        filters=[
            {"variable": "Age", "op": "between", "value": [40, 50]},
            {"variable": "Sex", "op": "==", "value": "F"},
        ],
    )
    assert result["n_in"] == 60
    assert len(result["flow"]) == 3  # initial + 2 criteria
    flow_png = Path(result["flow_figure_path"])
    assert flow_png.is_file() and flow_png.stat().st_size > 0  # CONSORT figure rendered
    # Verify the subset really matches the criteria.
    from medmcp_cohort.engine import load_anndata

    obs = cast("pd.DataFrame", load_anndata(result["anndata_path"]).obs)
    ages = cast("pd.Series", pd.to_numeric(obs["Age"]))
    assert (obs["Sex"] == "F").all()
    assert bool(((ages >= 40) & (ages <= 50)).all())
    assert result["n_out"] == obs.shape[0]


def test_filtered_cohort_feeds_correlation(tmp_path: Path) -> None:
    """The filtered cohort is a normal cohort that correlate can consume."""
    h5ad = _cohort(tmp_path)
    sub = define_cohort(
        Path(h5ad),
        output_dir=tmp_path / "out",
        filters=[{"variable": "Age", "op": ">=", "value": 30}],
    )
    result = correlate(Path(sub["anndata_path"]), x="lesion_volume_ml", y="EDSS")
    assert result["n"] == sub["n_out"]


def test_in_and_numeric_equality(tmp_path: Path) -> None:
    """'in' on a category and '==' on a numeric both work."""
    h5ad = _cohort(tmp_path)
    res_in = define_cohort(
        Path(h5ad),
        output_dir=tmp_path / "o1",
        filters=[{"variable": "Sex", "op": "in", "value": ["F", "M"]}],
    )
    assert res_in["n_out"] == 60  # both sexes -> everyone
    res_eq = define_cohort(
        Path(h5ad),
        output_dir=tmp_path / "o2",
        filters=[{"variable": "EDSS", "op": "==", "value": 0}],
    )
    from medmcp_cohort.engine import load_anndata

    eq_obs = cast("pd.DataFrame", load_anndata(res_eq["anndata_path"]).obs)
    assert bool((cast("pd.Series", pd.to_numeric(eq_obs["EDSS"])) == 0).all())


def test_unknown_variable_raises(tmp_path: Path) -> None:
    """A criterion on an absent variable is an explicit error."""
    h5ad = _cohort(tmp_path)
    with pytest.raises(KeyError):
        define_cohort(
            Path(h5ad),
            output_dir=tmp_path / "out",
            filters=[{"variable": "nope", "op": ">", "value": 1}],
        )
