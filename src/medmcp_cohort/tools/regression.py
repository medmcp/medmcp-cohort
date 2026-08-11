"""Tool: multivariable regression over the cohort."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict


class RegressResult(TypedDict):
    """Result of a regression.

    Attributes:
        coefficients_path: Absolute path to the coefficient table CSV.
        model: The model fitted.
        outcome: The outcome variable.
        n: Number of complete observations used.
        coefficients: Tidy fixed-effect coefficients (term, coef, p_value, CI).
        _render: Mandatory display instructions for this result.
    """

    coefficients_path: str
    model: str
    outcome: str
    n: int
    coefficients: list[dict[str, object]]
    _render: str


def regress(
    anndata_path: Path,
    output_dir: Path,
    outcome: str,
    predictors: list[str],
    model: Literal["ols", "logistic", "ordinal", "mixedlm"] = "ols",
    groups: str | None = None,
) -> RegressResult:
    """Fit a multivariable regression of an outcome on predictors (statsmodels).

    Adjusts for confounders (e.g. EDSS ~ lesion_volume + age + sex). The model is
    an explicit choice the user approves — for an **ordinal** score like EDSS,
    ``ordinal`` is usually right; ``ols`` treats it as continuous. Use ``mixedlm``
    for repeated measures in a longitudinal cohort (pass ``groups`` = subject id).

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        output_dir: Workspace directory for the coefficient CSV. Writing outside it
            is not permitted.
        outcome: The dependent variable.
        predictors: Independent variables (numeric used as-is, others encoded).
        model: ``"ols"``, ``"logistic"`` (binary outcome), ``"ordinal"`` (EDSS),
            or ``"mixedlm"`` (repeated measures).
        groups: Grouping variable for ``mixedlm`` (e.g. the subject id).

    Returns:
        A :class:`RegressResult` with the coefficient table.
    """
    # Imported here, not at module scope: this pulls in ehrapy/anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import fit_regression, load_anndata, save_table

    adata = load_anndata(anndata_path)
    coefficients, meta = fit_regression(
        adata, outcome=outcome, predictors=predictors, model=model, groups=groups
    )
    dest = save_table(coefficients, Path(output_dir) / f"regression_{outcome}.csv")
    return RegressResult(
        coefficients_path=str(dest),
        model=str(meta["model"]),
        outcome=str(meta["outcome"]),
        n=int(meta["n"]),  # type: ignore[arg-type]
        coefficients=coefficients.to_dict("records"),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Show the model, outcome, n, and the coefficient table (term, coef, 95% CI, "
            "p-value). Interpret each predictor's coefficient holding the others fixed.\n"
            "If the outcome is an ordinal score (e.g. EDSS) and model is 'ols', note that "
            "ordinal regression is usually more appropriate, and let the user decide.\n"
            "p-values are unadjusted for multiple comparisons. Report aggregate results "
            "only, never row-level subject values.\n"
            "NEXT ACTION: offer a different model/covariates, or a figure of a key "
            "predictor (export_cohort, then medmcp-stats make_figure)."
        ),
    )
