"""Cohort definition: inclusion/exclusion filtering with a per-step flow.

Subsetting a cohort is a tool, not something the agent should hand-write: this
applies criteria to an AnnData and returns the filtered cohort plus a CONSORT-style
count after each criterion (the inclusion/exclusion flow).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, cast

import anndata as ad
import pandas as pd

FilterOp = Literal["==", "!=", ">", ">=", "<", "<=", "in", "between"]


@dataclass(frozen=True)
class FilterStep:
    """One inclusion/exclusion step: a description, the surviving count, who it removed."""

    description: str
    n_remaining: int
    excluded: tuple[str, ...] = field(default=())


def _mask_for(obs: pd.DataFrame, variable: str, op: FilterOp, value: object) -> pd.Series:
    """Build a boolean mask for one criterion (missing values fail numeric ops)."""
    if variable not in obs.columns:
        raise KeyError(f"variable {variable!r} not in cohort columns: {list(obs.columns)}")
    series = cast("pd.Series", obs[variable])
    numeric = cast("pd.Series", pd.to_numeric(series, errors="coerce"))

    if op in (">", ">=", "<", "<="):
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
        return (numeric >= float(bounds[0])) & (numeric <= float(bounds[1]))

    if op == "in":
        allowed = [str(v) for v in cast("list[object]", value)]
        return series.astype(str).isin(allowed)

    # == / != : numeric comparison when both sides are numeric, else string.
    numeric_value = cast("pd.Series", pd.to_numeric(pd.Series([value]), errors="coerce")).iloc[0]
    if pd.notna(numeric_value) and bool(numeric.notna().any()):
        equal = numeric == numeric_value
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
        before = mask.copy()
        mask &= _mask_for(obs, variable, op, value)
        removed = tuple(str(name) for name in obs.index[(before & ~mask).to_numpy()])
        steps.append(FilterStep(f"{variable} {op} {value!r}", int(mask.sum()), removed))
    return adata[mask.to_numpy()].copy(), steps


def cohort_flow_record(adata: ad.AnnData, steps: list[FilterStep]) -> dict[str, object]:
    """The flow of :func:`filter_cohort` as JSON-ready data, with ids per step.

    Observations are written as ``[subject, session]`` pairs (session empty for a
    cross-sectional cohort), so ``flow_diagram`` can match them to the subjects
    and sessions of an imaging selection.

    Args:
        adata: The cohort before filtering.
        steps: The steps :func:`filter_cohort` returned for it.

    Returns:
        ``{"unit", "initial", "steps": [{"criterion", "n_remaining", "excluded"}]}``.
    """
    obs = cast("pd.DataFrame", adata.obs)
    subject_col = adata.uns.get("subject_col")
    session_col = adata.uns.get("session_col")
    names = [str(name) for name in obs.index]
    if subject_col in obs.columns and session_col in obs.columns:
        subjects = obs[subject_col].astype(str).tolist()
        sessions = obs[session_col].astype(str).tolist()
        unit = "subject-sessions"
    else:
        subjects, sessions, unit = names, [""] * len(names), "subjects"
    pair = {name: [s, t] for name, s, t in zip(names, subjects, sessions, strict=True)}
    return {
        "unit": unit,
        "initial": [pair[name] for name in names],
        "steps": [
            {
                "criterion": step.description,
                "n_remaining": step.n_remaining,
                "excluded": [pair[name] for name in step.excluded],
            }
            for step in steps
        ],
    }
