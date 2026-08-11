"""Tool: publication-style cohort summary (Table 1)."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict


class SummaryResult(TypedDict):
    """Result of building a Table 1.

    Attributes:
        csv_path: Absolute path to the Table 1 as CSV.
        markdown_path: Absolute path to the Table 1 as Markdown.
        n_subjects: Number of observations summarised.
        groupby: The stratifying variable, if any.
        preview: The rendered Table 1 as text (for display).
        _render: Mandatory display instructions for this result.
    """

    csv_path: str
    markdown_path: str
    n_subjects: int
    groupby: str | None
    preview: str
    _render: str


def summarize_cohort(
    cohort_path: Path,
    output_dir: Path,
    groupby: str | None = None,
    columns: list[str] | None = None,
) -> SummaryResult:
    """Build a Table 1 (summary statistics) for the cohort, optionally by group.

    Args:
        cohort_path: Absolute path to the cohort ``.h5ad``.
        output_dir: Workspace directory for the outputs. Writing outside it is not
            permitted.
        groupby: Optional variable to stratify by (adds per-group columns and a
            p-value). For ordinal/skewed variables, the p-value uses tableone's
            non-parametric option where appropriate.
        columns: Variables to summarise (default: numeric features + low-cardinality
            categoricals).

    Returns:
        A :class:`SummaryResult` with the table written as CSV and Markdown.
    """
    # Imported here, not at module scope: this pulls in ehrapy/anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import cohort_table_one, load_anndata

    adata = load_anndata(cohort_path)
    table = cohort_table_one(adata, columns=columns, groupby=groupby)
    rendered = table.tableone

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "table1.csv"
    markdown_path = out / "table1.md"
    rendered.to_csv(csv_path)
    markdown_path.write_text(rendered.to_markdown())

    return SummaryResult(
        csv_path=str(csv_path),
        markdown_path=str(markdown_path),
        n_subjects=int(adata.n_obs),
        groupby=groupby,
        preview=str(table),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Show the preview (the Table 1). Mention n_subjects and, if grouped, the "
            "grouping variable.\n"
            "If a p-value column is present, remind the user it is unadjusted for "
            "multiple comparisons and that group tests assume the chosen variable types.\n"
            "Report only aggregate statistics — never row-level subject values.\n"
            "NEXT ACTION: propose an association or, if grouped, comparing the groups: "
            "export_cohort (no scans_dir), then medmcp-stats correlate or compare_groups "
            "on its clinical_path."
        ),
    )
