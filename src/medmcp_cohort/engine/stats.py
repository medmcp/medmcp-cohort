"""Association statistics over the AnnData cohort.

The stack never silently chooses a statistical test: the method is an explicit
parameter. These functions additionally return a non-binding ``advisory`` string
(e.g. "EDSS looks ordinal — prefer Spearman") so the agent can surface a caveat
to the user at the approval gate without the tool overriding their choice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import anndata as ad
import pandas as pd
import pingouin as pg
from statsmodels.stats.multitest import multipletests

CorrelationMethod = Literal["pearson", "spearman", "kendall"]

_MAX_DISTINCT_FOR_ORDINAL = 15
_SKEW_THRESHOLD = 1.0
_MIN_N_FOR_SKEW = 8


@dataclass(frozen=True)
class CorrelationResult:
    """Outcome of a (partial) correlation between two cohort variables.

    Attributes:
        method: The correlation method used.
        n: Number of complete observations entering the test.
        r: Correlation coefficient.
        p_value: Two-sided p-value.
        ci95: Lower and upper bounds of the 95% confidence interval.
        covariates: Variables partialled out (empty for a simple correlation).
        advisory: Non-binding caveats about method suitability for these data.
    """

    method: CorrelationMethod
    n: int
    r: float
    p_value: float
    ci95: tuple[float, float]
    covariates: tuple[str, ...]
    advisory: str


def _numeric_series(obs: pd.DataFrame, column: str) -> pd.Series:
    """Return a cohort column coerced to numeric (non-numeric become NaN)."""
    if column not in obs.columns:
        raise KeyError(f"variable {column!r} not in cohort columns: {list(obs.columns)}")
    return cast("pd.Series", pd.to_numeric(obs[column], errors="coerce"))


def _build_advisory(obs: pd.DataFrame, columns: tuple[str, str], method: str) -> str:
    """Compose non-binding caveats about the chosen method for these variables."""
    notes: list[str] = []
    for column in columns:
        series = _numeric_series(obs, column).dropna()
        distinct = int(series.nunique())
        if method == "pearson" and 0 < distinct <= _MAX_DISTINCT_FOR_ORDINAL:
            notes.append(
                f"{column!r} has only {distinct} distinct values and may be ordinal; "
                "Spearman is usually more appropriate than Pearson."
            )
        if len(series) >= _MIN_N_FOR_SKEW:
            skew = float(series.skew())
            if abs(skew) > _SKEW_THRESHOLD:
                notes.append(
                    f"{column!r} is skewed (skewness={skew:.1f}); consider a log "
                    "transform or a non-parametric method."
                )
    return " ".join(notes) if notes else "No statistical caveats detected for the chosen method."


def correlate_variables(
    adata: ad.AnnData,
    *,
    x: str,
    y: str,
    method: CorrelationMethod = "spearman",
    covariates: tuple[str, ...] | None = None,
) -> CorrelationResult:
    """Correlate two cohort variables, optionally adjusting for covariates.

    Args:
        adata: The cohort. Variables are read from ``.obs``.
        x: First variable name.
        y: Second variable name.
        method: ``"spearman"`` (default), ``"pearson"``, or ``"kendall"``.
        covariates: Variables to partial out. When given, a partial correlation
            is computed (covariate columns must be numeric).

    Returns:
        A :class:`CorrelationResult`.

    Raises:
        KeyError: If a named variable is absent from the cohort.
        ValueError: If fewer than three complete observations remain.
    """
    covars = tuple(covariates or ())
    obs = cast("pd.DataFrame", adata.obs)
    frame = pd.DataFrame({name: _numeric_series(obs, name) for name in (x, y, *covars)}).dropna()
    n = int(frame.shape[0])
    if n < 3:
        raise ValueError(f"need at least 3 complete observations, got {n}")

    if covars:
        result = pg.partial_corr(data=frame, x=x, y=y, covar=list(covars), method=method)
    else:
        result = pg.corr(x=frame[x], y=frame[y], method=method)

    row = result.iloc[0]
    ci = row["CI95"]
    return CorrelationResult(
        method=method,
        n=n,
        r=float(row["r"]),
        p_value=float(row["p_val"]),
        ci95=(float(ci[0]), float(ci[1])),
        covariates=covars,
        advisory=_build_advisory(obs, (x, y), method),
    )


def screen_correlations(
    adata: ad.AnnData,
    *,
    outcome: str,
    variables: list[str],
    method: CorrelationMethod = "spearman",
    covariates: tuple[str, ...] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Correlate many variables against one outcome, with FDR correction.

    Screens each of ``variables`` against ``outcome`` (optionally adjusting for
    ``covariates``) and applies Benjamini-Hochberg FDR across the set, so multiple
    testing is accounted for rather than ignored.

    Args:
        adata: The cohort.
        outcome: The variable every candidate is correlated against.
        variables: Candidate variables to screen.
        method: Correlation method.
        covariates: Variables to partial out.
        alpha: FDR level for the ``significant`` flag.

    Returns:
        A table (variable, n, r, p_value, p_adjusted, significant), sorted by
        p-value. Variables with too few observations get NaN and are excluded
        from the correction.
    """
    rows: list[dict[str, object]] = []
    for variable in variables:
        try:
            result = correlate_variables(
                adata, x=variable, y=outcome, method=method, covariates=covariates
            )
            rows.append(
                {"variable": variable, "n": result.n, "r": result.r, "p_value": result.p_value}
            )
        except ValueError:
            rows.append({"variable": variable, "n": 0, "r": float("nan"), "p_value": float("nan")})

    table = pd.DataFrame(rows)
    table["p_adjusted"] = float("nan")
    table["significant"] = False
    valid = table["p_value"].notna()
    if bool(valid.any()):
        correction = multipletests(
            table.loc[valid, "p_value"].to_numpy(), alpha=alpha, method="fdr_bh"
        )
        table.loc[valid, "p_adjusted"] = correction[1]
        table.loc[valid, "significant"] = correction[0]
    return table.sort_values("p_value", na_position="last").reset_index(drop=True)
