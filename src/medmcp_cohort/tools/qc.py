"""Tool: quality-control report for a cohort."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict


class QCResult(TypedDict):
    """Result of a cohort QC pass.

    Attributes:
        report_path: Absolute path to the per-variable QC CSV.
        n_subjects: Number of observations.
        n_variables: Number of variables assessed.
        variables_with_missing: Variables that have any missing values.
        advisories: Variable -> non-binding caveat (only where one applies).
        _render: Mandatory display instructions for this result.
    """

    report_path: str
    n_subjects: int
    n_variables: int
    variables_with_missing: dict[str, float]
    advisories: dict[str, str]
    _render: str


def qc_report(cohort_path: Path, output_dir: Path) -> QCResult:
    """Assess a cohort's data quality: missingness, types, ranges, and advisories.

    Writes a per-variable CSV and surfaces missing-data and method advisories
    (e.g. "EDSS is ordinal — prefer Spearman"). The advisories are informational;
    the user still chooses every statistical test.

    Args:
        cohort_path: Absolute path to the cohort ``.h5ad``.
        output_dir: Workspace directory for the QC CSV. Writing outside it is not
            permitted.

    Returns:
        A :class:`QCResult` summarising the report.
    """
    # Imported here, not at module scope: this pulls in ehrapy/anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import cohort_qc, load_anndata, save_table

    adata = load_anndata(cohort_path)
    table = cohort_qc(adata)
    dest = save_table(table, Path(output_dir) / "qc_report.csv")

    records = table.to_dict("records")
    variables_with_missing = {
        str(r["variable"]): float(r["missing_pct"]) for r in records if r["missing_pct"] > 0
    }
    advisories = {str(r["variable"]): str(r["advisory"]) for r in records if r["advisory"]}
    return QCResult(
        report_path=str(dest),
        n_subjects=int(adata.n_obs),
        n_variables=int(table.shape[0]),
        variables_with_missing=variables_with_missing,
        advisories=advisories,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Summarise n_subjects and n_variables, list variables_with_missing (with "
            "their %), and relay every advisory verbatim.\n"
            "Treat advisories as recommendations, not decisions: when proposing a test, "
            "let the user pick the method.\n"
            "Do not display row-level subject values.\n"
            "NEXT ACTION: propose handling missing data if needed (imputation is an "
            "explicit, user-approved step), then a Table 1 (summarize_cohort) or an "
            "association."
        ),
    )
