"""Tool: draw the participant flow diagram from the selection files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning

if TYPE_CHECKING:
    import pandas as pd

_MAX_WARNINGS = 10


class FlowSource(TypedDict):
    """One source of flow steps, in the order the steps happened.

    Attributes:
        kind: ``"selection"``: the ``criteria_path`` (or ``selection_path``) of
            ``select_series``; must come first. ``"confirmed"``: the
            ``provenance_path`` of ``confirm_selection`` (subject-sessions left out
            at the review, series not chosen for a role); right after the
            selection, or first. ``"cohort"``: the ``flow_path``
            of ``define_cohort``. ``"exclusions"``: a CSV with ``subject_id``
            and a ``reason``, optionally ``session_id`` and ``series_uid`` or
            ``path`` (e.g. failed QC, failed segmentation). ``"findings"``: the
            ``discrepancies_path`` of ``check_dataset``; needs ``kinds``.
        path: The file.
        label: Optional box text for an exclusions or findings step.
        kinds: For findings: the finding kinds the user chose to exclude.
        severities: For findings: optionally only these severities.
    """

    kind: Literal["selection", "confirmed", "cohort", "exclusions", "findings"]
    path: str
    label: NotRequired[str]
    kinds: NotRequired[list[str]]
    severities: NotRequired[list[Literal["error", "warning", "info"]]]


class FlowStepCounts(TypedDict):
    """Counts of one step, read from its source file.

    Attributes:
        step: Step number (1 = the start).
        label: The criterion or exclusion applied.
        source: The kind and file the step came from.
        remaining: Subjects / sessions / series left (null where not counted).
        excluded: Units removed by this step.
        reasons: Units removed per reason.
        shown: Whether the figure draws this step (steps removing nothing are
            left out unless ``show_empty_steps``).
    """

    step: int
    label: str
    source: str
    remaining: dict[str, int | None]
    excluded: dict[str, int | None]
    reasons: list[dict[str, object]]
    shown: bool


class FlowDiagramResult(NoticeField):
    """The flow diagram and its counts.

    Attributes:
        summary: One sentence with the start and end counts.
        units: The units counted in every box (subjects, sessions, series).
        steps: Counts per step, from the data files.
        counts_table_markdown: The counts as a table, ready to show.
        counts_path: CSV with the counts per step and reason.
        png_path: The diagram as PNG.
        svg_path: The diagram as SVG.
        pdf_path: The diagram as PDF.
        sidecar_paths: The ``.json`` sidecars: ``<name>.json`` for the figure (all
            three formats) and ``<name>_counts.json`` for the counts.
        warnings: Exclusion rows that matched nothing still in the flow.
        _render: Mandatory display instructions for this result.
    """

    summary: str
    units: list[str]
    steps: list[FlowStepCounts]
    counts_table_markdown: str
    counts_path: str
    png_path: str
    svg_path: str
    pdf_path: str
    sidecar_paths: list[str]
    warnings: list[str]
    _render: str


def flow_diagram(
    sources: list[FlowSource],
    output_dir: Path | None = None,
    title: str = "",
    layout: Literal["consort"] = "consort",
    start_label: str | None = None,
    final_label: str = "Included in the analysis",
    show_empty_steps: bool = False,
    show_sources: bool = True,
    name: str = "flow_diagram",
) -> FlowDiagramResult:
    """Use this for a participant flow diagram (CONSORT / STARD / STROBE / CLAIM figure).

    Draws who was assessed, excluded at each step and why, and analysed, from
    the files the selection tools wrote: the ``select_series`` flow (index ->
    localizers -> plane / sequence -> same-session requirement), the
    ``confirm_selection`` record (one series per role), then in the given order
    exclusion lists (failed QC, failed segmentation), chosen
    ``check_dataset`` findings and a ``define_cohort`` flow. Every count is
    computed from those files and given in subjects, sessions and series. Offer
    it after the selection is final and before the analysis.

    Args:
        sources: The step sources in order, e.g.
            ``[{"kind": "selection", "path": "<criteria_path>"},
            {"kind": "exclusions", "path": "/work/qc_fail.csv"}]``.
        output_dir: Optional; leave it out. Folder for the figure and the
            counts CSV, by default ``results/medmcp/cohort/`` in the workspace. A
            folder given is used as it is; never a dataset folder.
        title: Optional figure title.
        layout: ``"consort"``: vertical main boxes, exclusions in boxes to the
            side. (The STARD index-test branches need test results, which no
            source records.)
        start_label: Optional text of the first box (default: the first step,
            e.g. "All series in the index").
        final_label: Text of the last box.
        show_empty_steps: Also draw steps that removed nothing.
        show_sources: Print the source files under the figure.
        name: Base name of the output files (``<name>.png/.svg/.pdf``,
            ``<name>_counts.csv``).

    Returns:
        A :class:`FlowDiagramResult` with the counts and the figure paths.

    Raises:
        ValueError: If a source is in the wrong place or not the file its kind
            says (the message says which).
        FileNotFoundError: If a source file is missing.
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in pandas and matplotlib,
    # and importing them eagerly would slow every startup handshake.
    import re

    from medmcp_cohort.engine.dataset_query import markdown_table
    from medmcp_cohort.engine.flow import (
        build_flow,
        counts_frame,
        format_counts,
        render_flow,
        visible_steps,
    )

    if layout != "consort":
        raise ValueError("layout must be 'consort'")
    flow = build_flow([dict(source) for source in sources])
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "flow_diagram"
    out_dir = _files.output_path(stem, ".png", output_dir=output_dir).parent

    files = list(dict.fromkeys(step.source_path for step in flow.steps))
    tag = {path: f"[{number}]" for number, path in enumerate(files, start=1)}
    footnote = (
        "Sources: "
        + "; ".join(
            f"{tag[path]} {kind} {Path(path).name}"
            for path, kind in dict.fromkeys(
                (step.source_path, step.source_kind) for step in flow.steps
            )
        )
        if show_sources
        else ""
    )
    figures = render_flow(
        flow,
        out_dir / stem,
        title=title,
        start_label=start_label,
        final_label=final_label,
        show_empty_steps=show_empty_steps,
        footnote=footnote,
        source_tags=tag if show_sources else None,
    )
    counts = counts_frame(flow)
    counts_path = out_dir / f"{stem}_counts.csv"
    counts.to_csv(counts_path, index=False)
    inputs = list(dict.fromkeys(str(source["path"]) for source in sources))
    parameters: dict[str, object] = {
        "sources": [dict(source) for source in sources],
        "title": title,
        "layout": layout,
        "start_label": start_label,
        "final_label": final_label,
        "show_empty_steps": show_empty_steps,
        "show_sources": show_sources,
    }
    formats = {suffix: str(path.resolve()) for suffix, path in figures.items()}
    sidecars = [
        # One sidecar for the figure in its three formats (<name>.json).
        _files.sidecar(
            figures["png"],
            tool="flow_diagram",
            sources=inputs,
            parameters=parameters,
            extra={"Formats": formats},
        ),
        _files.sidecar(counts_path, tool="flow_diagram", sources=inputs, parameters=parameters),
    ]

    shown = set(visible_steps(flow, show_empty_steps=show_empty_steps))
    steps = [
        FlowStepCounts(
            step=number,
            label=step.label,
            source=f"{tag[step.source_path]} {step.source_kind}: {step.source_path}",
            remaining=step.remaining.as_dict(),
            excluded=step.excluded.as_dict() if number > 1 else {},
            reasons=[
                {"reason": reason.reason, **reason.excluded.as_dict()} for reason in step.reasons
            ],
            shown=number - 1 in shown,
        )
        for number, step in enumerate(flow.steps, start=1)
    ]
    table = counts.copy()
    table["source"] = [tag[str(path)] for path in table["source_path"]]
    columns = ["step", "source", "label", "reason"]
    columns += [f"n_{unit}" for unit in flow.units]
    columns += [f"excluded_{unit}" for unit in flow.units]
    shown_table = cast("pd.DataFrame", table[columns])
    shown_table = shown_table.astype(object).where(shown_table.notna(), "")
    first, last = flow.steps[0], flow.steps[-1]
    sentence = (
        f"From {format_counts(first.remaining, flow.units)} at the start to "
        f"{format_counts(last.remaining, flow.units)} after {len(flow.steps) - 1} steps "
        f"from {len(files)} source file(s)."
    )
    sources_text = "; ".join(f"{tag[path]} {path}" for path in files)
    reply = FlowDiagramResult(
        summary=sentence,
        units=list(flow.units),
        steps=steps,
        counts_table_markdown=markdown_table(shown_table, 200),
        counts_path=str(counts_path.resolve()),
        png_path=str(figures["png"].resolve()),
        svg_path=str(figures["svg"].resolve()),
        pdf_path=str(figures["pdf"].resolve()),
        sidecar_paths=[path for path in sidecars if path],
        warnings=flow.warnings[:_MAX_WARNINGS],
        _render=(
            "DISPLAY RULES — follow exactly. Every count comes from the source files; never "
            "change, round or add a count.\n"
            f"SAY THIS SENTENCE: {sentence}\n"
            "Show counts_table_markdown as it is (rows with a reason break a step down; "
            "the source column [n] names the file each box came from: "
            f"{sources_text}).\n"
            "Give png_path (the viewer renders it) and say that svg_path and pdf_path hold "
            "the same figure for the manuscript, counts_path the counts.\n"
            "Each box states its units (subjects, sessions, series): name them, do not "
            "call series or sessions 'patients'.\n"
            "If warnings is not empty, say that those exclusion rows matched nothing still "
            "in the flow and were not counted.\n"
            "NEXT ACTION: ask whether the boxes read right for the paper (labels, which "
            "steps to show), then continue with the analysis."
        ),
    )
    announce(
        reply,
        data_folder_warning(
            output_dir, [str(source.get("path")) for source in sources if source.get("path")]
        ),
    )
    return reply
