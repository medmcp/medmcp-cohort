"""Tool: time-to-event (survival) analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict


class SurvivalResult(TypedDict):
    """Result of a survival analysis.

    Attributes:
        summary_path: Absolute path to the summary CSV (KM per-group, or Cox HRs).
        model: ``"km"`` or ``"cox"``.
        summary: The summary rows (group medians, or hazard ratios).
        logrank_p: Log-rank p-value across groups (KM with groups), else None.
        n: Observations used (Cox), else None.
        _render: Mandatory display instructions for this result.
    """

    summary_path: str
    model: str
    summary: list[dict[str, object]]
    logrank_p: float | None
    n: int | None
    _render: str


def survival(
    anndata_path: Path,
    output_dir: Path,
    duration: str,
    event: str,
    model: Literal["km", "cox"] = "km",
    covariates: list[str] | None = None,
    groups: str | None = None,
) -> SurvivalResult:
    """Time-to-event analysis: Kaplan-Meier or Cox proportional hazards (lifelines).

    For outcomes like time-to-EDSS-progression. ``event`` is the 0/1 indicator
    (1 = event observed, 0 = censored). ``km`` estimates survival (per ``groups``,
    with a log-rank test); ``cox`` gives covariate-adjusted hazard ratios.

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        output_dir: Workspace directory for the summary CSV. Writing outside it is
            not permitted.
        duration: Time-to-event/censoring column.
        event: Event indicator column (1 = event, 0 = censored).
        model: ``"km"`` (Kaplan-Meier) or ``"cox"`` (Cox PH).
        covariates: Covariates for ``cox`` (adjusted hazard ratios).
        groups: Stratifying variable for ``km`` (adds a log-rank test).

    Returns:
        A :class:`SurvivalResult`.
    """
    # Imported here, not at module scope: this pulls in ehrapy/anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import fit_survival, load_anndata, save_table

    adata = load_anndata(anndata_path)
    summary, meta = fit_survival(
        adata, duration=duration, event=event, model=model, covariates=covariates, groups=groups
    )
    dest = save_table(summary, Path(output_dir) / f"survival_{model}_{duration}.csv")
    return SurvivalResult(
        summary_path=str(dest),
        model=str(meta["model"]),
        summary=summary.to_dict("records"),
        logrank_p=meta.get("logrank_p"),  # type: ignore[arg-type]
        n=meta.get("n"),  # type: ignore[arg-type]
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "For km: report each group's n, events, and median survival (None = not "
            "reached), and the logrank_p if present. For cox: report each covariate's "
            "hazard ratio with its 95% CI and p-value, interpreted as the multiplicative "
            "change in hazard.\n"
            "p-values are unadjusted for multiple comparisons. Report aggregate results "
            "only, never row-level subject values.\n"
            "NEXT ACTION: offer a Cox model adjusting for more covariates, or a "
            "comparison across a different grouping."
        ),
    )
