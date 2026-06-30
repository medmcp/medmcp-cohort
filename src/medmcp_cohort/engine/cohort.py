"""Cohort definition: inclusion/exclusion filtering with a per-step flow.

Subsetting a cohort is a tool, not something the agent should hand-write: this
applies criteria to an AnnData and returns the filtered cohort plus a CONSORT-style
count after each criterion (the inclusion/exclusion flow).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import anndata as ad
import pandas as pd

FilterOp = Literal["==", "!=", ">", ">=", "<", "<=", "in", "between"]


@dataclass(frozen=True)
class FilterStep:
    """One inclusion/exclusion step: a human description and the surviving count."""

    description: str
    n_remaining: int


def _mask_for(obs: pd.DataFrame, variable: str, op: FilterOp, value: object) -> pd.Series:
    """Build a boolean mask for one criterion (missing values fail numeric ops)."""
    if variable not in obs.columns:
        raise KeyError(f"variable {variable!r} not in cohort columns: {list(obs.columns)}")
    series = obs[variable]

    if op in (">", ">=", "<", "<="):
        numeric = pd.to_numeric(series, errors="coerce")
        threshold = float(cast("float", value))
        if op == ">":
            return numeric > threshold
        if op == ">=":
            return numeric >= threshold
        if op == "<":
            return numeric < threshold
        return numeric <= threshold

    if op == "between":
        bounds = cast("list[float]", value)
        numeric = pd.to_numeric(series, errors="coerce")
        return (numeric >= float(bounds[0])) & (numeric <= float(bounds[1]))

    if op == "in":
        allowed = [str(v) for v in cast("list[object]", value)]
        return series.astype(str).isin(allowed)

    # == / != : numeric comparison when both sides are numeric, else string.
    numeric_series = pd.to_numeric(series, errors="coerce")
    numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(numeric_value) and bool(numeric_series.notna().any()):
        equal = numeric_series == numeric_value
    else:
        equal = series.astype(str) == str(value)
    return equal if op == "==" else ~equal


def filter_cohort(
    adata: ad.AnnData, filters: list[dict[str, object]]
) -> tuple[ad.AnnData, list[FilterStep]]:
    """Apply inclusion/exclusion criteria (AND-combined) to a cohort.

    Args:
        adata: The cohort.
        filters: Criteria, each ``{"variable": str, "op": FilterOp, "value": ...}``.
            ``between``/``in`` take a list value; comparisons take a scalar.

    Returns:
        ``(filtered_cohort, steps)`` where ``steps`` is the surviving count after
        each criterion (the first step is the initial cohort).

    Raises:
        KeyError: If a criterion names an absent variable.
    """
    obs = cast("pd.DataFrame", adata.obs)
    mask = pd.Series(True, index=obs.index)
    steps = [FilterStep("initial cohort", int(adata.n_obs))]
    for criterion in filters:
        variable = str(criterion["variable"])
        op = cast("FilterOp", criterion["op"])
        value = criterion["value"]
        mask &= _mask_for(obs, variable, op, value)
        steps.append(FilterStep(f"{variable} {op} {value!r}", int(mask.sum())))
    return adata[mask.to_numpy()].copy(), steps
