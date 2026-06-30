"""Time-to-event analysis: Kaplan-Meier and Cox proportional hazards (lifelines).

For outcomes like time-to-EDSS-progression. Kaplan-Meier estimates survival
(optionally per group, with a log-rank test); Cox gives covariate-adjusted hazard
ratios. ``event`` is the 0/1 indicator (1 = event observed, 0 = censored).
"""

from __future__ import annotations

import math
from typing import cast

import anndata as ad
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test


def _num(obs: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a cohort column to numeric."""
    return cast("pd.Series", pd.to_numeric(obs[column], errors="coerce"))


def _median(fitter: KaplanMeierFitter) -> float | None:
    """Median survival, or None if not reached (infinite)."""
    median = float(fitter.median_survival_time_)
    return median if math.isfinite(median) else None


def fit_kaplan_meier(
    obs: pd.DataFrame, *, duration: str, event: str, groups: str | None = None
) -> tuple[pd.DataFrame, float | None]:
    """Kaplan-Meier survival, optionally stratified with a log-rank test.

    Returns a per-group summary (n, events, median survival) and the log-rank
    p-value (None when ``groups`` is not given).
    """
    frame = pd.DataFrame({"dur": _num(obs, duration), "ev": _num(obs, event)})
    if groups:
        frame["grp"] = cast("pd.Series", obs[groups]).astype(str)
    frame = frame.dropna(subset=["dur", "ev"])

    labels = [str(g) for g in sorted(frame["grp"].unique())] if groups else ["all"]
    rows: list[dict[str, object]] = []
    for label in labels:
        sub = frame if not groups else frame[frame["grp"] == label]
        fitter = KaplanMeierFitter().fit(sub["dur"], event_observed=sub["ev"])
        rows.append(
            {
                "group": label,
                "n": int(sub.shape[0]),
                "events": int(sub["ev"].sum()),
                "median_survival": _median(fitter),
            }
        )

    logrank_p: float | None = None
    if groups and len(labels) >= 2:
        test = multivariate_logrank_test(frame["dur"], frame["grp"], frame["ev"])
        logrank_p = float(test.p_value)
    return pd.DataFrame(rows), logrank_p


def fit_cox(
    obs: pd.DataFrame,
    *,
    duration: str,
    event: str,
    covariates: list[str],
    numeric_features: set[str],
) -> tuple[pd.DataFrame, int]:
    """Cox proportional-hazards model; returns a hazard-ratio table and n."""
    data: dict[str, pd.Series] = {"dur": _num(obs, duration), "ev": _num(obs, event)}
    for covariate in covariates:
        if covariate in numeric_features:
            data[covariate] = _num(obs, covariate)
        else:
            data[covariate] = cast("pd.Series", obs[covariate]).astype(str)
    frame = pd.get_dummies(pd.DataFrame(data).dropna(), drop_first=True)

    cox = CoxPHFitter().fit(frame, duration_col="dur", event_col="ev")
    summary = cast("pd.DataFrame", cox.summary)
    rows: list[dict[str, object]] = []
    for term in summary.index:
        rows.append(
            {
                "covariate": str(term),
                "hazard_ratio": round(float(summary.loc[term, "exp(coef)"]), 4),
                "coef": round(float(summary.loc[term, "coef"]), 4),
                "p_value": float(summary.loc[term, "p"]),
                "hr_low": round(float(summary.loc[term, "exp(coef) lower 95%"]), 4),
                "hr_high": round(float(summary.loc[term, "exp(coef) upper 95%"]), 4),
            }
        )
    return pd.DataFrame(rows), int(frame.shape[0])


def fit_survival(
    adata: ad.AnnData,
    *,
    duration: str,
    event: str,
    model: str,
    covariates: list[str] | None = None,
    groups: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit a survival model.

    Args:
        adata: The cohort.
        duration: Time-to-event/censoring column.
        event: Event indicator column (1 = event, 0 = censored).
        model: ``"km"`` (Kaplan-Meier) or ``"cox"`` (Cox PH).
        covariates: Covariates for ``cox``.
        groups: Stratifying variable for ``km`` (adds a log-rank test).

    Returns:
        ``(summary, meta)`` — the survival/HR table and a summary dict.

    Raises:
        KeyError: If a named variable is absent.
        ValueError: If ``cox`` is requested without covariates.
    """
    obs = cast("pd.DataFrame", adata.obs)
    numeric_features = {str(name) for name in adata.var_names}
    needed = [duration, event, *(covariates or []), *([groups] if groups else [])]
    for variable in needed:
        if variable not in obs.columns:
            raise KeyError(f"variable {variable!r} not in cohort columns: {list(obs.columns)}")

    if model == "km":
        summary, logrank_p = fit_kaplan_meier(obs, duration=duration, event=event, groups=groups)
        events = int(np.nansum(_num(obs, event).to_numpy()))
        meta: dict[str, object] = {"model": "km", "logrank_p": logrank_p, "events": events}
        return summary, meta
    if model == "cox":
        if not covariates:
            raise ValueError("cox requires covariates")
        summary, n = fit_cox(
            obs,
            duration=duration,
            event=event,
            covariates=covariates,
            numeric_features=numeric_features,
        )
        return summary, {"model": "cox", "n": n}
    raise ValueError(f"unknown model {model!r}; use 'km' or 'cox'")
