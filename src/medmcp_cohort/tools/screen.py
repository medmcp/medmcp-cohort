"""Tool: screen many variables against an outcome with FDR correction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning


class ScreenResult(NoticeField):
    """Result of a multi-variable correlation screen.

    Attributes:
        results_path: Absolute path to the results CSV.
        sidecar_path: Its ``.json`` sidecar (the cohort, the settings).
        outcome: The outcome screened against.
        method: Correlation method used.
        n_tested: Number of variables tested.
        n_significant: Number significant after FDR.
        results: Per-variable rows (variable, n, r, p_value, p_adjusted, significant).
        _render: Mandatory display instructions for this result.
    """

    results_path: str
    sidecar_path: str | None
    outcome: str
    method: str
    n_tested: int
    n_significant: int
    results: list[dict[str, object]]
    _render: str


def correlate_many(
    anndata_path: Path,
    outcome: str,
    variables: list[str],
    method: Literal["pearson", "spearman", "kendall"] = "spearman",
    covariates: list[str] | None = None,
    alpha: float = 0.05,
    output_dir: Path | None = None,
) -> ScreenResult:
    """Correlate many variables against one outcome, corrected for multiple testing.

    Screens each variable against ``outcome`` and applies Benjamini-Hochberg FDR
    across the set — so testing many biomarkers does not inflate false positives.
    Use this instead of running ``correlate`` repeatedly.

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        outcome: The variable every candidate is correlated against.
        variables: Candidate variables to screen.
        method: ``"spearman"`` (default), ``"pearson"``, or ``"kendall"``.
        covariates: Optional variables to partial out of every correlation.
        alpha: FDR level for the ``significant`` flag.
        output_dir: Optional; leave it out. Folder for ``screen_<outcome>.csv``, by default
            ``results/medmcp/cohort/`` in the workspace. A folder given is used as
            it is.

    Returns:
        A :class:`ScreenResult` sorted by raw p-value.
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import load_anndata, save_table, screen_correlations

    adata = load_anndata(anndata_path)
    table = screen_correlations(
        adata,
        outcome=outcome,
        variables=variables,
        method=method,
        covariates=tuple(covariates) if covariates else None,
        alpha=alpha,
    )
    dest = save_table(table, _files.output_path(f"screen_{outcome}", ".csv", output_dir=output_dir))
    sidecar = _files.sidecar(
        dest,
        tool="correlate_many",
        sources=[anndata_path],
        parameters={
            "outcome": outcome,
            "variables": variables,
            "method": method,
            "covariates": covariates,
            "alpha": alpha,
        },
    )

    records: list[dict[str, object]] = []
    for record in table.to_dict("records"):
        clean: dict[str, object] = {
            str(key): (None if isinstance(value, float) and math.isnan(value) else value)
            for key, value in record.items()
        }
        records.append(clean)
    n_significant = int(table["significant"].sum())
    reply = ScreenResult(
        results_path=str(dest),
        sidecar_path=sidecar,
        outcome=outcome,
        method=method,
        n_tested=int(table.shape[0]),
        n_significant=n_significant,
        results=records,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report n_tested and n_significant, then the table sorted by p_value with "
            "BOTH the raw p_value and the FDR-adjusted p_adjusted. Call a result "
            "significant only by p_adjusted (after correction), not the raw p.\n"
            "Variables with n=0 had too few observations and were excluded from "
            "correction. Report aggregate statistics only.\n"
            "NEXT ACTION: offer to follow up a top hit with a scatter plot or an "
            "adjusted (partial) correlation / regression."
        ),
    )
    announce(reply, data_folder_warning(output_dir, [anndata_path]))
    return reply
