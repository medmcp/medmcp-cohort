"""Association tools over the AnnData cohort."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict


class CorrelateResult(TypedDict):
    """Result of a (partial) correlation between two cohort variables.

    Attributes:
        method: Correlation method used.
        n: Number of complete observations entering the test.
        r: Correlation coefficient.
        p_value: Two-sided p-value.
        ci95: 95% confidence interval as ``[low, high]``.
        covariates: Variables partialled out (empty for a simple correlation).
        advisory: Non-binding caveats about method suitability for these data.
        _render: Mandatory display instructions for this result.
    """

    method: str
    n: int
    r: float
    p_value: float
    ci95: list[float]
    covariates: list[str]
    advisory: str
    _render: str


def correlate(
    anndata_path: Path,
    x: str,
    y: str,
    method: Literal["pearson", "spearman", "kendall"] = "spearman",
    covariates: list[str] | None = None,
) -> CorrelateResult:
    """Correlate two variables in a cohort, optionally adjusting for covariates.

    The method is never chosen for the user: pass it explicitly. Spearman is the
    default because clinical scores (e.g. EDSS) are typically ordinal. When
    ``covariates`` are given, a partial correlation is computed.

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        x: First variable name (a column of the cohort).
        y: Second variable name (a column of the cohort).
        method: ``"spearman"`` (default), ``"pearson"``, or ``"kendall"``.
        covariates: Optional variables to partial out (e.g. ``["age", "sex"]``).

    Returns:
        A :class:`CorrelateResult`, including a non-binding ``advisory``.
    """
    # Imported here, not at module scope: this pulls in ehrapy/anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import correlate_variables, load_anndata

    adata = load_anndata(anndata_path)
    result = correlate_variables(
        adata, x=x, y=y, method=method, covariates=tuple(covariates) if covariates else None
    )
    return CorrelateResult(
        method=result.method,
        n=result.n,
        r=result.r,
        p_value=result.p_value,
        ci95=[result.ci95[0], result.ci95[1]],
        covariates=list(result.covariates),
        advisory=result.advisory,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report r, the 95% CI, the p-value, n, and the method. If covariates were "
            "used, say the correlation is adjusted for them.\n"
            "ALWAYS relay the advisory verbatim before interpreting the result, and let "
            "the user decide whether to re-run with a different method.\n"
            "Do not call a result 'significant' without stating the method and n.\n"
            "NEXT ACTION: ask whether to adjust for additional covariates or run a "
            "different association."
        ),
    )
