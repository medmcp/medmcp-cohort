"""Tool: per-subject EDSS follow-up and time to an EDSS milestone."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, TypedDict


class DisabilityResult(TypedDict):
    """Result of ms_disability_events.

    Attributes:
        output_path: The per-subject ``.csv``.
        log_path: The JSON record next to it: inputs (with SHA-256), options, counts.
        subjects: Subjects in the result.
        eligible: Subjects meeting every eligibility rule (``eligible`` = 1).
        events: Milestone events among the eligible subjects.
        columns: Column names of the result.
        counts: Visit rows read, left out (and why), used; subjects with no baseline.
        tell_the_user: Short findings to say first.
        _render: Mandatory display instructions for this result.
    """

    output_path: str
    log_path: str
    subjects: int
    eligible: int
    events: int | None
    columns: list[str]
    counts: dict[str, int]
    tell_the_user: list[str]
    _render: str


def ms_disability_events(
    visits_path: str,
    output_path: Path,
    subject_column: str,
    date_column: str,
    edss_column: str,
    baseline_path: str | None = None,
    baseline_date_column: str | None = None,
    baseline_subject_column: str | None = None,
    baseline_visit: Literal["nearest", "before", "after"] = "nearest",
    baseline_window_days: float = 90.0,
    milestone_edss: float | None = 6.0,
    min_followup_visits: int = 1,
    max_gap_days: float | None = None,
    min_followup_days: float | None = None,
    date_format: str | None = None,
    sheet: str | None = None,
    overwrite: bool = False,
) -> DisabilityResult:
    """Per-subject EDSS follow-up: baseline EDSS, visit pattern, time to an EDSS milestone.

    Use it for "time to EDSS 6.0", "does baseline lesion volume predict reaching
    EDSS 6", or to check who has enough follow-up. Input: one row per EDSS visit
    (subject, date, EDSS), and a table with one baseline date per subject (e.g.
    the baseline MRI). Without a baseline table, each subject's first visit is
    the baseline.

    Per subject it writes one row:

    - ``baseline_edss`` from the visit nearest the baseline date (or the last
      before, or the first after: ``baseline_visit``) within
      ``baseline_window_days``; ``baseline_visit_days`` is that visit's date
      minus the baseline date.
    - ``n_visits``, ``n_followup_visits`` (visits after the baseline visit),
      ``last_visit_date``, ``followup_days`` (baseline date to last visit) and
      ``max_gap_days`` (largest gap between consecutive visits from the
      baseline visit on).
    - With ``milestone_edss``: ``event`` (1 = a follow-up visit with EDSS at or
      above it), ``event_date``, ``event_edss``, ``time_days`` and
      ``time_years`` from the baseline date to the first such visit, or to the
      last visit when censored; ``milestone_at_baseline``.
    - ``eligible`` (1/0) and ``excluded_reason``: a baseline visit was found, at
      least ``min_followup_visits`` follow-up visits, no gap over
      ``max_gap_days`` (e.g. 730 for "a visit at least every two years"),
      follow-up of at least ``min_followup_days`` (e.g. 182 for six months),
      and EDSS below the milestone at baseline. No subject is dropped.

    The event is the first visit at or above the milestone; it is not
    confirmed at a later visit. Confirmed disability accrual (CDA), roving
    baselines and PIRA/RAW are not computed by this tool. It computes no
    statistics: pass ``output_path`` to medmcp-stats ``survival_analysis``
    with ``duration="time_days"``, ``event="event"`` and
    ``where=["eligible == 1"]``. Visit rows with no date, no EDSS or an EDSS
    outside 0-10 are left out and counted.

    Args:
        visits_path: Absolute path of the visits table (CSV/TSV/Excel).
        output_path: Absolute path of the ``.csv`` to write.
        subject_column: Subject column of the visits table.
        date_column: Visit date column.
        edss_column: EDSS column.
        baseline_path: Table with one baseline date per subject (e.g. scan dates).
        baseline_date_column: Its baseline date column.
        baseline_subject_column: Its subject column (default: subject_column).
        baseline_visit: Which visit gives the baseline EDSS: nearest, before, after.
        baseline_window_days: Largest distance from the baseline date to that visit.
        milestone_edss: EDSS at or above which the event counts; null for none.
        min_followup_visits: Eligibility: follow-up visits needed (at least 1).
        max_gap_days: Eligibility: largest allowed gap between visits.
        min_followup_days: Eligibility: shortest follow-up from the baseline date.
        date_format: strptime format of the dates, e.g. ``%d.%m.%Y``.
        sheet: Excel sheet of the visits table.
        overwrite: Replace an existing output.

    Returns:
        A :class:`DisabilityResult`.

    Raises:
        FileExistsError: The output exists and ``overwrite`` is false.
        ValueError: Unknown columns, dates that are numbers, a subject listed twice
            in the baseline table, or an output that is not a ``.csv``.
    """
    from medmcp_cohort.engine.anndata_io import save_table
    from medmcp_cohort.engine.disability import disability_events
    from medmcp_cohort.engine.transform import read_inputs

    out = Path(output_path)
    if out.suffix.lower() != ".csv":
        raise ValueError(f"output_path must end in .csv: {out}")
    log_path = out.with_name(out.name[: -len(".csv")] + ".events.json")
    if not overwrite and (out.exists() or log_path.exists()):
        raise FileExistsError(
            f"{out if out.exists() else log_path} already exists; pass overwrite=True to "
            "replace it, or choose another output_path"
        )
    visits, records, _ = read_inputs(visits_path, sheet=sheet, source_columns=False)
    inputs: list[dict[str, Any]] = [{**r, "role": "visits"} for r in records]
    baselines = None
    if baseline_path:
        baselines, brecords, _ = read_inputs(baseline_path, source_columns=False)
        inputs += [{**r, "role": "baselines"} for r in brecords]
    if out.resolve() in {Path(r["path"]).resolve() for r in inputs}:
        raise ValueError("output_path is one of the inputs; choose another name")
    run = disability_events(
        visits,
        subject=subject_column,
        date=date_column,
        edss=edss_column,
        baselines=baselines,
        baseline_subject=baseline_subject_column,
        baseline_date=baseline_date_column,
        baseline_direction=baseline_visit,
        baseline_window_days=baseline_window_days,
        milestone=milestone_edss,
        min_followup_visits=min_followup_visits,
        max_gap_days=max_gap_days,
        min_followup_days=min_followup_days,
        date_format=date_format,
    )
    save_table(run.frame, out)
    events = run.counts.get("events_eligible") if milestone_edss is not None else None
    tell = [
        f"{run.counts['subjects']} subject(s); {run.counts['eligible']} eligible"
        + (
            f", {events} reached EDSS ≥ {milestone_edss:g} (first visit, unconfirmed)"
            if events is not None
            else ""
        ),
        *run.notes,
    ]
    log = {
        "tool": "medmcp-cohort ms_disability_events",
        "output": str(out),
        "inputs": inputs,
        "options": {
            "subject_column": subject_column,
            "date_column": date_column,
            "edss_column": edss_column,
            "baseline_date_column": baseline_date_column,
            "baseline_subject_column": baseline_subject_column,
            "baseline_visit": baseline_visit,
            "baseline_window_days": baseline_window_days,
            "milestone_edss": milestone_edss,
            "min_followup_visits": min_followup_visits,
            "max_gap_days": max_gap_days,
            "min_followup_days": min_followup_days,
            "date_format": date_format,
        },
        "counts": run.counts,
        "notes": run.notes,
    }
    log_path.write_text(json.dumps(log, indent=1, default=str))
    return DisabilityResult(
        output_path=str(out),
        log_path=str(log_path),
        subjects=run.counts["subjects"],
        eligible=run.counts["eligible"],
        events=events,
        columns=[str(c) for c in run.frame.columns],
        counts=run.counts,
        tell_the_user=tell[:8],
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Say tell_the_user first: subjects, eligible, events, and every visit row left "
            "out. Then the eligibility rules used and the output_path. Do NOT display subject "
            "identifiers, dates or row values.\n"
            "NEXT ACTION: join covariates (e.g. lesion volume, age) with transform_table, "
            "then medmcp-stats survival_analysis on the CSV with duration='time_days', "
            "event='event', where=['eligible == 1']. Do not compute statistics here."
        ),
    )
