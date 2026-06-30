"""Cohort quality control: per-variable missingness, types, ranges, advisories.

Numeric feature metrics come from ehrapy (``ep.pp.qc_metrics``, citable); the
non-binding advisories (ordinal/skew) are the stack's own and exist to *inform*
the user's choice of statistical test, never to override it.
"""

from __future__ import annotations

from typing import cast

import anndata as ad
import ehrapy as ep
import pandas as pd

_MAX_DISTINCT_ORDINAL = 15
_SKEW_THRESHOLD = 1.0
_MIN_N_FOR_SKEW = 8


def _variable_advisory(series: pd.Series, *, is_numeric: bool, n_unique: int) -> str:
    """Compose non-binding caveats about a single variable."""
    if not is_numeric:
        return ""
    notes: list[str] = []
    values = cast("pd.Series", pd.to_numeric(series, errors="coerce")).dropna()
    if 0 < n_unique <= _MAX_DISTINCT_ORDINAL:
        notes.append(
            f"only {n_unique} distinct values — may be ordinal; prefer Spearman / "
            "ordinal methods over Pearson / OLS"
        )
    if len(values) >= _MIN_N_FOR_SKEW:
        skew = float(values.skew())
        if abs(skew) > _SKEW_THRESHOLD:
            notes.append(
                f"skewed (skewness={skew:.1f}); consider a log transform or non-parametric test"
            )
    return "; ".join(notes)


def cohort_qc(adata: ad.AnnData) -> pd.DataFrame:
    """Build a per-variable QC table for a cohort.

    Args:
        adata: The cohort. Variables are read from ``.obs``; numeric features
            (``.var_names``) additionally get ehrapy QC metrics.

    Returns:
        One row per variable with: ``variable``, ``kind`` (numeric/categorical),
        ``n_missing``, ``missing_pct``, ``n_unique``, numeric ``mean``/``std``/
        ``min``/``max`` where applicable, and a non-binding ``advisory``.
    """
    obs = cast("pd.DataFrame", adata.obs)
    n_obs = adata.n_obs
    numeric_features = {str(name) for name in adata.var_names}
    var_metrics: pd.DataFrame | None = None
    if numeric_features:
        _, var_metrics = ep.pp.qc_metrics(adata.copy())  # pyright: ignore[reportPrivateImportUsage]

    rows: list[dict[str, object]] = []
    for column in map(str, obs.columns):
        series = cast("pd.Series", obs[column])
        is_numeric = column in numeric_features
        n_missing = int(series.isna().sum())
        n_unique = int(series.nunique(dropna=True))
        row: dict[str, object] = {
            "variable": column,
            "kind": "numeric" if is_numeric else "categorical",
            "n_missing": n_missing,
            "missing_pct": round(100 * n_missing / n_obs, 2) if n_obs else 0.0,
            "n_unique": n_unique,
        }
        if is_numeric and var_metrics is not None and column in var_metrics.index:
            metrics = var_metrics.loc[column]
            row["mean"] = round(float(metrics["mean"]), 3)
            row["std"] = round(float(metrics["standard_deviation"]), 3)
            row["min"] = float(metrics["min"])
            row["max"] = float(metrics["max"])
        row["advisory"] = _variable_advisory(series, is_numeric=is_numeric, n_unique=n_unique)
        rows.append(row)
    return pd.DataFrame(rows)
