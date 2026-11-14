"""Tool: define a cohort by inclusion/exclusion filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict

_MIN_USEFUL_N = 3


class Filter(TypedDict):
    """One inclusion/exclusion criterion.

    Attributes:
        variable: The cohort variable to filter on.
        op: Comparison operator. ``"between"``/``"in"`` take a list ``value``;
            the others take a scalar.
        value: The comparison value (scalar, or list for ``between``/``in``).
    """

    variable: str
    op: Literal["==", "!=", ">", ">=", "<", "<=", "in", "between"]
    value: object


class DefineCohortResult(TypedDict):
    """Result of defining a cohort by filtering.

    Attributes:
        anndata_path: Absolute path to the filtered cohort ``.h5ad``.
        n_in: Observations before filtering.
        n_out: Observations after filtering.
        flow: Inclusion/exclusion flow — surviving count after each criterion.
        flow_figure_path: Absolute path to the CONSORT-style flow PNG.
        flow_path: JSON with each criterion's count and the ids it excluded, the
            input ``flow_diagram`` reads.
        _render: Mandatory display instructions for this result.
    """

    anndata_path: str
    n_in: int
    n_out: int
    flow: list[str]
    flow_figure_path: str
    flow_path: str
    _render: str


def define_cohort(
    anndata_path: Path,
    output_dir: Path,
    filters: list[Filter],
    name: str = "cohort",
) -> DefineCohortResult:
    """Select a sub-cohort by inclusion/exclusion criteria, written as a new .h5ad.

    Use this to subset before analysis (e.g. females aged 40-50) rather than
    hand-filtering. Criteria are AND-combined and the surviving count after each is
    reported as an inclusion/exclusion flow. For longitudinal cohorts, criteria
    apply per observation (subject-visit).

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        output_dir: Workspace directory for the filtered ``.h5ad``. Writing outside
            it is not permitted.
        filters: A list of criteria, e.g.
            ``[{"variable": "Age", "op": "between", "value": [40, 50]},
            {"variable": "Sex", "op": "==", "value": "F"}]``.
        name: Base name for the output file (default ``"cohort"``).

    Returns:
        A :class:`DefineCohortResult` with the filtered cohort and the flow.
    """
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    import json

    from medmcp_cohort.engine import (
        cohort_flow_record,
        filter_cohort,
        load_anndata,
        render_cohort_flow,
        save_anndata,
    )

    adata = load_anndata(anndata_path)
    filtered, steps = filter_cohort(adata, [dict(f) for f in filters])
    dest = save_anndata(filtered, Path(output_dir) / f"{name}.h5ad")
    flow = [f"{step.description}: {step.n_remaining}" for step in steps]
    figure = Path(output_dir) / f"{name}_flow.png"
    render_cohort_flow([(step.description, step.n_remaining) for step in steps], figure)
    flow_path = Path(output_dir) / f"{name}_flow.json"
    flow_path.write_text(json.dumps(cohort_flow_record(adata, steps), indent=1) + "\n", "utf-8")
    return DefineCohortResult(
        anndata_path=str(dest),
        n_in=int(adata.n_obs),
        n_out=int(filtered.n_obs),
        flow=flow,
        flow_figure_path=str(figure),
        flow_path=str(flow_path.resolve()),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Show the inclusion/exclusion flow (each line: criterion -> remaining count) "
            "and the final n_out. A CONSORT-style flow figure is at flow_figure_path "
            "(the viewer renders it).\n"
            f"If n_out < {_MIN_USEFUL_N}, warn that the sub-cohort is too small to analyse "
            "and suggest relaxing a criterion — do not proceed to statistics.\n"
            "Report only aggregate counts, never row-level subject values.\n"
            "NEXT ACTION: for any statistic, table or figure on this sub-cohort (Table 1, "
            "comparison, correlation, regression, survival, plot), call export_cohort "
            "(no scans_dir) and pass its clinical_path as table_path to the medmcp-stats "
            "tool (table_one, compare_groups, correlate, regress, survival_analysis, "
            "make_figure)."
        ),
    )
