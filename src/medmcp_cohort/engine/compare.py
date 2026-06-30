"""Stratify a cohort by a variable and compare an outcome across groups.

Delivers the "stratify by biomarker" step: bin a numeric biomarker (e.g. lesion
load into quantiles) or use a categorical group, then compare an outcome across
groups with an appropriate test. The test is reported (and overridable), never
silently imposed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import anndata as ad
import pandas as pd
from scipy import stats

CompareMethod = Literal["auto", "mannwhitney", "ttest", "kruskal", "anova", "chi2"]


@dataclass(frozen=True)
class ComparisonResult:
    """Outcome of a between-group comparison.

    Attributes:
        method: The test actually run.
        statistic: The test statistic.
        p_value: The p-value.
        group_sizes: Group label -> n.
        summary: Per-group descriptive table (counts, or median/mean for numeric).
        advisory: Non-binding note about test choice.
    """

    method: str
    statistic: float
    p_value: float
    group_sizes: dict[str, int]
    summary: pd.DataFrame
    advisory: str


def _grouping(
    obs: pd.DataFrame, group: str, numeric_features: set[str], n_bins: int | None
) -> pd.Series:
    """Return a categorical grouping Series, binning a numeric group if requested."""
    if group in numeric_features and n_bins:
        numeric = cast("pd.Series", pd.to_numeric(obs[group], errors="coerce"))
        return cast("pd.Series", pd.qcut(numeric, q=n_bins, duplicates="drop")).astype(str)
    return cast("pd.Series", obs[group]).astype(str)


def compare_groups(
    adata: ad.AnnData,
    *,
    value: str,
    group: str,
    method: CompareMethod = "auto",
    n_bins: int | None = None,
) -> ComparisonResult:
    """Compare ``value`` across groups defined by ``group``.

    Args:
        adata: The cohort.
        value: The variable compared across groups (numeric → distribution test;
            non-numeric → chi-square of counts).
        group: The grouping variable. If numeric and ``n_bins`` is set, it is cut
            into that many quantile bins (e.g. lesion-load tertiles).
        method: ``"auto"`` (non-parametric / chi-square by default), or an explicit
            ``"mannwhitney"``/``"ttest"`` (2 groups), ``"kruskal"``/``"anova"``
            (≥2 groups), or ``"chi2"``.
        n_bins: Quantile bins for a numeric ``group`` (2 = median split, etc.).

    Returns:
        A :class:`ComparisonResult`.

    Raises:
        KeyError: If a named variable is absent.
        ValueError: If fewer than two non-empty groups exist, or a 2-group test is
            requested with a different number of groups.
    """
    obs = cast("pd.DataFrame", adata.obs)
    numeric_features = {str(name) for name in adata.var_names}
    for variable in (value, group):
        if variable not in obs.columns:
            raise KeyError(f"variable {variable!r} not in cohort columns: {list(obs.columns)}")

    grouping = _grouping(obs, group, numeric_features, n_bins)
    value_is_numeric = value in numeric_features
    frame = pd.DataFrame({"__group__": grouping})
    frame["__value__"] = (
        pd.to_numeric(obs[value], errors="coerce") if value_is_numeric else obs[value].astype(str)
    )
    frame = frame.dropna()
    labels = [str(g) for g in sorted(frame["__group__"].unique())]
    if len(labels) < 2:
        raise ValueError(f"need at least 2 non-empty groups, got {len(labels)}")

    chosen = method
    if chosen == "auto":
        if not value_is_numeric:
            chosen = "chi2"
        else:
            chosen = "mannwhitney" if len(labels) == 2 else "kruskal"

    if chosen == "chi2":
        table = pd.crosstab(frame["__group__"], frame["__value__"])
        result = cast("tuple[float, float, object, object]", stats.chi2_contingency(table))
        statistic, p_value = float(result[0]), float(result[1])
        summary = table
    else:
        arrays = [
            frame.loc[frame["__group__"] == label, "__value__"].to_numpy() for label in labels
        ]
        if chosen in ("mannwhitney", "ttest") and len(arrays) != 2:
            raise ValueError(f"{chosen} needs exactly 2 groups, got {len(arrays)}")
        test = cast(
            "tuple[float, float]",
            {
                "mannwhitney": lambda: stats.mannwhitneyu(arrays[0], arrays[1]),
                "ttest": lambda: stats.ttest_ind(arrays[0], arrays[1]),
                "kruskal": lambda: stats.kruskal(*arrays),
                "anova": lambda: stats.f_oneway(*arrays),
            }[chosen](),
        )
        statistic, p_value = float(test[0]), float(test[1])
        summary = (
            frame.groupby("__group__")["__value__"]
            .agg(["count", "median", "mean"])
            .round(3)
            .reset_index()
            .rename(columns={"__group__": group})
        )

    sizes = {label: int((frame["__group__"] == label).sum()) for label in labels}
    advisory = ""
    if value_is_numeric and chosen in ("ttest", "anova"):
        advisory = (
            f"{value!r}: {chosen} assumes approximately normal data; for ordinal/skewed "
            "clinical variables a non-parametric test (mannwhitney/kruskal) is safer."
        )
    return ComparisonResult(chosen, statistic, p_value, sizes, summary, advisory)
