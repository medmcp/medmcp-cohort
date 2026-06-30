"""Multivariable regression over the cohort (statsmodels).

Models EDSS-style outcomes properly, adjusting for confounders: linear (OLS),
logistic, ordinal (the right choice for EDSS), and mixed-effects (repeated
measures in longitudinal cohorts). Categorical predictors are encoded
automatically; the threshold/variance nuisance parameters are not reported.
"""

from __future__ import annotations

import re
from typing import Literal, cast

import anndata as ad
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel

RegressionModel = Literal["ols", "logistic", "ordinal", "mixedlm"]


def _relabel(term: str, inverse: dict[str, str]) -> str:
    """Map a formula term's safe placeholders back to original column names."""
    for safe, original in inverse.items():
        term = re.sub(rf"\b{safe}\b", original, term)
    return term


def _coef_table(result: object) -> pd.DataFrame:
    """Tidy fixed-effect coefficients; drop ordinal cutpoints + variance terms."""
    params = cast("pd.Series", result.params)  # type: ignore[attr-defined]
    bse = cast("pd.Series", result.bse)  # type: ignore[attr-defined]
    pvalues = cast("pd.Series", result.pvalues)  # type: ignore[attr-defined]
    conf = cast("pd.DataFrame", result.conf_int())  # type: ignore[attr-defined]
    rows: list[dict[str, object]] = []
    for term in params.index:
        label = str(term)
        if "/" in label or label.endswith("Var"):  # ordinal cutpoints / mixedlm variance
            continue
        low, high = conf.loc[term]
        rows.append(
            {
                "term": label,
                # Keep precision: tiny coefficients (e.g. per-mm3 effects) must not
                # round to 0 next to a significant p-value.
                "coef": round(float(params[term]), 6),
                "std_err": round(float(bse[term]), 6),
                "p_value": float(pvalues[term]),
                "ci_low": round(float(low), 6),
                "ci_high": round(float(high), 6),
            }
        )
    return pd.DataFrame(rows)


def fit_regression(
    adata: ad.AnnData,
    *,
    outcome: str,
    predictors: list[str],
    model: RegressionModel,
    groups: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit a regression of ``outcome`` on ``predictors``.

    Args:
        adata: The cohort (variables read from ``.obs``).
        outcome: The dependent variable.
        predictors: Independent variables (numeric used as-is, others encoded).
        model: ``"ols"``, ``"logistic"`` (binary outcome), ``"ordinal"`` (e.g.
            EDSS), or ``"mixedlm"`` (repeated measures; needs ``groups``).
        groups: Grouping variable for ``mixedlm`` (e.g. subject id).

    Returns:
        ``(coefficients, meta)`` — a tidy coefficient table and a summary dict.

    Raises:
        KeyError: If a named variable is absent.
        ValueError: If the outcome is unsuitable for the model, or ``mixedlm`` is
            requested without ``groups``.
    """
    obs = cast("pd.DataFrame", adata.obs)
    numeric_features = {str(name) for name in adata.var_names}
    for variable in [outcome, *predictors, *([groups] if groups else [])]:
        if variable not in obs.columns:
            raise KeyError(f"variable {variable!r} not in cohort columns: {list(obs.columns)}")
    if model == "mixedlm" and not groups:
        raise ValueError("mixedlm requires 'groups' (e.g. the subject id)")

    # Use safe placeholder column names in the formula (so any original name —
    # spaces, symbols — works), then map coefficient terms back afterwards.
    safe = {var: f"x{i}" for i, var in enumerate([outcome, *predictors])}
    frame = pd.DataFrame(index=obs.index)
    if model == "logistic":
        distinct = list(pd.unique(obs[outcome].dropna()))
        if len(distinct) != 2:
            raise ValueError(f"logistic needs a binary outcome; {outcome!r} has {len(distinct)}")
        ordered = sorted(distinct, key=str)
        mapped = cast("pd.Series", obs[outcome]).map({ordered[0]: 0, ordered[1]: 1})
        binary = cast("pd.Series", pd.to_numeric(mapped, errors="coerce"))
        frame[safe[outcome]] = binary.astype(float)
    else:
        frame[safe[outcome]] = pd.to_numeric(obs[outcome], errors="coerce")

    numeric_predictors = [p for p in predictors if p in numeric_features]
    for predictor in predictors:
        if predictor in numeric_features:
            frame[safe[predictor]] = pd.to_numeric(obs[predictor], errors="coerce")
        else:
            frame[safe[predictor]] = obs[predictor].astype(str)
    if groups:
        frame["g"] = obs[groups].astype(str)
    frame = frame.dropna(subset=[safe[outcome], *[safe[p] for p in numeric_predictors]])

    terms = " + ".join(safe[p] if p in numeric_features else f"C({safe[p]})" for p in predictors)
    formula = f"{safe[outcome]} ~ {terms}"

    if model == "ols":
        result = smf.ols(formula, data=frame).fit()
    elif model == "logistic":
        result = smf.logit(formula, data=frame).fit(disp=False)
    elif model == "ordinal":
        result = OrderedModel.from_formula(formula, data=frame, distr="logit").fit(
            method="bfgs", disp=False
        )
    else:  # mixedlm
        result = smf.mixedlm(formula, data=frame, groups=frame["g"]).fit()

    inverse = {safe_name: original for original, safe_name in safe.items()}
    coefficients = _coef_table(result)
    coefficients["term"] = [_relabel(str(term), inverse) for term in coefficients["term"]]
    meta: dict[str, object] = {
        "model": model,
        "outcome": outcome,
        "predictors": list(predictors),
        "n": int(frame.shape[0]),
    }
    return coefficients, meta
