"""Tool: stratify a cohort and compare an outcome across groups."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict

from medmcp_cohort.tools.workspace import check_output_inside


class CompareResult(TypedDict):
    """Result of a between-group comparison.

    Attributes:
        summary_path: Absolute path to the per-group summary CSV.
        value: The variable compared.
        group: The grouping variable.
        method: The test actually run.
        group_sizes: Group label -> n.
        statistic: Test statistic.
        p_value: Test p-value.
        advisory: Non-binding note about test choice.
        _render: Mandatory display instructions for this result.
    """

    summary_path: str
    value: str
    group: str
    method: str
    group_sizes: dict[str, int]
    statistic: float
    p_value: float
    advisory: str
    _render: str


def compare_groups(
    anndata_path: Path,
    output_dir: Path,
    value: str,
    group: str,
    method: Literal["auto", "mannwhitney", "ttest", "kruskal", "anova", "chi2"] = "auto",
    n_bins: int | None = None,
) -> CompareResult:
    """Stratify the cohort by ``group`` and compare ``value`` across the groups.

    For "stratify by biomarker", set ``group`` to the biomarker and ``n_bins`` to
    cut it into quantile bins (e.g. lesion-load tertiles), then compare the clinical
    ``value`` (e.g. EDSS). The test defaults to a non-parametric one (safer for
    ordinal/skewed clinical data); pass ``method`` to choose explicitly.

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        output_dir: Workspace directory for the summary CSV. Writing outside it is
            not permitted.
        value: The variable compared across groups.
        group: The grouping variable (binned if numeric and ``n_bins`` is set).
        method: ``"auto"`` or an explicit test (see above).
        n_bins: Quantile bins for a numeric ``group`` (2 = median split).

    Returns:
        A :class:`CompareResult`.
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import compare_groups as _compare_groups
    from medmcp_cohort.engine import load_anndata, save_table

    adata = load_anndata(anndata_path)
    result = _compare_groups(adata, value=value, group=group, method=method, n_bins=n_bins)
    dest = save_table(result.summary, Path(output_dir) / f"compare_{value}_by_{group}.csv")
    return CompareResult(
        summary_path=str(dest),
        value=value,
        group=group,
        method=result.method,
        group_sizes=result.group_sizes,
        statistic=round(result.statistic, 4),
        p_value=result.p_value,
        advisory=result.advisory,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report the group_sizes, the test (method), the statistic and p-value, and "
            "the per-group summary. Relay any advisory verbatim.\n"
            "The p-value is unadjusted for multiple comparisons. Report aggregate "
            "statistics only, never row-level subject values.\n"
            "NEXT ACTION: offer a plot (box/violin of value by group) or a different test."
        ),
    )
