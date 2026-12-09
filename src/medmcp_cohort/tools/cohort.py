"""Tool: define a cohort by inclusion/exclusion filtering."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, TypedDict

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning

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


class DefineCohortResult(NoticeField):
    """Result of defining a cohort by filtering.

    Attributes:
        anndata_path: Absolute path to the filtered cohort ``.h5ad``.
        sidecar_paths: The ``.json`` sidecars of the files written (sources,
            tool, criteria).
        n_in: Observations before filtering.
        n_out: Observations after filtering.
        flow: Inclusion/exclusion flow — surviving count after each criterion.
        flow_figure_path: Absolute path to the CONSORT-style flow PNG
            (``<name>_flow-figure.png``).
        flow_path: JSON with each criterion's count and the ids it excluded, the
            input ``flow_diagram`` reads.
        _render: Mandatory display instructions for this result.
    """

    anndata_path: str
    sidecar_paths: list[str]
    n_in: int
    n_out: int
    flow: list[str]
    flow_figure_path: str
    flow_path: str
    _render: str


def _same_file(a: Path, b: Path) -> bool:
    """Whether *a* and *b* are one file (same resolved path, or links to one)."""
    if a.resolve() == b.resolve():
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def define_cohort(
    anndata_path: Path,
    filters: list[Filter],
    output_dir: Path | None = None,
    name: str | None = None,
) -> DefineCohortResult:
    """Select a sub-cohort by inclusion/exclusion criteria, written as a new .h5ad.

    Use this to subset before analysis (e.g. females aged 40-50) rather than
    hand-filtering. Criteria are AND-combined and the surviving count after each is
    reported as an inclusion/exclusion flow. For longitudinal cohorts, criteria
    apply per observation (subject-visit).

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        filters: A list of criteria, e.g.
            ``[{"variable": "Age", "op": "between", "value": [40, 50]},
            {"variable": "Sex", "op": "==", "value": "F"}]``.
        output_dir: Optional; leave it out. Folder for ``<name>.h5ad``,
            ``<name>_flow.json`` and ``<name>_flow-figure.png``, by default
            ``results/medmcp/cohort/`` in the workspace. A folder given is used as
            it is.
        name: Optional; leave it out. Base name of the output files, by default
            ``<input name>_filtered``, so the input is never overwritten; a name
            whose ``.h5ad`` would be the input itself is refused.

    Returns:
        A :class:`DefineCohortResult` with the filtered cohort and the flow.
    """
    check_output_inside(output_dir, "output_dir")
    from medmcp_cohort.engine.drafts import refuse_draft

    # A DRAFT review is not a selection or a data table: refuse it with the
    # confirm_selection call instead of reading it.
    refuse_draft([anndata_path], what="define_cohort")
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

    source = Path(anndata_path)
    name = name or f"{_files.stem(source)}_filtered"
    target = _files.output_path(name, ".h5ad", output_dir=output_dir)
    if _same_file(target, source):
        raise ValueError(
            f"refusing to write {target.resolve()}: it is the input cohort, and the "
            "filtered cohort never overwrites it. Nothing was changed. Leave name out "
            f"(it writes {source.stem}_filtered.h5ad) or pass another name or output_dir."
        )
    adata = load_anndata(source)
    filtered, steps = filter_cohort(adata, [dict(f) for f in filters])
    dest = save_anndata(filtered, target)
    flow = [f"{step.description}: {step.n_remaining}" for step in steps]
    # The figure is <name>_flow-figure.png, not <name>_flow.png: the sidecar of
    # that would be <name>_flow.json, the flow record itself.
    figure = target.with_name(f"{target.stem}_flow-figure.png")
    render_cohort_flow([(step.description, step.n_remaining) for step in steps], figure)
    flow_path = target.with_name(f"{target.stem}_flow.json")
    flow_path.write_text(json.dumps(cohort_flow_record(adata, steps), indent=1) + "\n", "utf-8")
    parameters: dict[str, object] = {"filters": [dict(f) for f in filters], "name": name}
    sidecars = [
        _files.sidecar(path, tool="define_cohort", sources=[source], parameters=parameters)
        for path in (dest, flow_path, figure)
    ]
    reply = DefineCohortResult(
        anndata_path=str(dest),
        sidecar_paths=[path for path in sidecars if path],
        n_in=int(adata.n_obs),
        n_out=int(filtered.n_obs),
        flow=flow,
        flow_figure_path=str(figure.resolve()),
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
    announce(reply, data_folder_warning(output_dir, [anndata_path]))
    return reply
