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
    min_visits_apart_days: float | None = None,
    cda: bool = False,
    cda_baseline: Literal["roving", "fixed"] = "roving",
    rebaseline_on: Literal["improvement", "none", "change", "worsening"] = "improvement",
    confirmation_days: float = 182.0,
    confirmation_tolerance_before_days: float = 0.0,
    confirmation_tolerance_after_days: float | None = None,
    relapses_path: str | None = None,
    relapse_subject_column: str | None = None,
    relapse_date_column: str | None = None,
    relapse_window_before_days: float = 30.0,
    relapse_window_after_days: float = 90.0,
    relapse_to_baseline_days: float = 30.0,
    relapse_to_confirmation_days: float = 30.0,
    date_format: str | None = None,
    sheet: str | None = None,
    overwrite: bool = False,
) -> DisabilityResult:
    """Per-subject EDSS outcomes: time to an EDSS milestone, confirmed disability accrual, PIRA/RAW.

    Use it for "time to EDSS 6.0", "time to first confirmed disability
    accrual (CDA) / PIRA", "does baseline lesion volume predict reaching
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
      follow-up of at least ``min_followup_days`` (from the baseline date),
      two EDSS visits at least ``min_visits_apart_days`` apart (e.g. 182: "two
      visits six months apart"), and EDSS below the milestone at baseline. No
      subject is dropped.
    - With ``cda=True``: confirmed disability accrual from the R package msprog
      (Montobbio et al.), run on the baseline visit and the later visits:
      ``cda_event``, ``cda_date``, ``cda_days``, ``cda_time_days`` (event or
      censored at the last visit), ``n_cda``, ``cda_from_edss`` → ``cda_edss``,
      ``cda_confirmed_date``. An increase counts by 1.5 from EDSS 0, 1.0 from
      1.0-5.0, 0.5 from 5.5, confirmed at a visit at least
      ``confirmation_days`` later (window ``-before``/``+after`` tolerance;
      no upper limit by default). ``cda_baseline="roving"`` moves the
      reference after each confirmed event and, with ``rebaseline_on=
      "improvement"``, after any confirmed decrease; ``"fixed"`` keeps the
      first visit. With ``relapses_path`` (subject, onset date): ``cda_type``
      PIRA / RAW / undefined, and ``pira_*`` and ``raw_*`` the same four
      columns for the first PIRA and first RAW. A CDA is RAW when its event
      visit lies from ``relapse_window_before_days`` before to
      ``relapse_window_after_days`` after a relapse onset; PIRA when neither
      the event nor the confirmation visit does; otherwise ``undefined`` (the
      confirmation visit is near a relapse). msprog also skips a baseline
      within ``relapse_to_baseline_days`` after an onset and a confirmation
      visit within ``relapse_to_confirmation_days`` after one. Without relapses
      there is no PIRA/RAW.

    Settings → msprog ``MSprog()`` arguments: cda_baseline → baseline;
    rebaseline_on → sub_threshold_rebl ("improvement"; "none" = msprog's
    default); confirmation_days → conf_days; tolerances → conf_tol_days;
    relapse_window_before/after_days (b, a) → relapse_indep event and conf
    ``(a, b)`` and relapse_assoc ``(a, b)``; relapse_to_baseline_days →
    relapse_to_bl; relapse_to_confirmation_days → relapse_to_conf; always
    event="multiple", outcome="edss", proceed_from="firstconf",
    relapse_to_event=0. The msprog version and every argument are in the log.

    The milestone ``event`` is the first visit at or above it, not confirmed.
    It computes no statistics: pass ``output_path`` to medmcp-stats
    ``survival_analysis`` with ``duration="time_days"``, ``event="event"``
    (or ``cda_time_days``/``cda_event``, ``pira_time_days``/``pira_event``)
    and ``where=["eligible == 1"]``. Visit rows with no date, no EDSS or an
    EDSS outside 0-10 are left out and counted.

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
        min_visits_apart_days: Eligibility: two EDSS visits at least this far apart.
        cda: Compute confirmed disability accrual with msprog.
        cda_baseline: Reference for CDA: roving or fixed.
        rebaseline_on: Which confirmed changes below the CDA step also move a
            roving reference: improvement, none, change, worsening.
        confirmation_days: Days from the event to the confirmation visit.
        confirmation_tolerance_before_days: How much earlier it may be.
        confirmation_tolerance_after_days: How much later it may be (null: any).
        relapses_path: Table with one row per relapse (subject, onset date).
        relapse_subject_column: Its subject column (default: subject_column).
        relapse_date_column: Its onset date column.
        relapse_window_before_days: A visit this many days before an onset is
            relapse-associated.
        relapse_window_after_days: ... and this many days after.
        relapse_to_baseline_days: No CDA reference this soon after an onset.
        relapse_to_confirmation_days: No confirmation visit this soon after an onset.
        date_format: strptime format of the dates, e.g. ``%d.%m.%Y``.
        sheet: Excel sheet of the visits table.
        overwrite: Replace an existing output.

    Returns:
        A :class:`DisabilityResult`.

    Raises:
        FileExistsError: The output exists and ``overwrite`` is false.
        ValueError: Unknown columns, dates that are numbers, a subject listed twice
            in the baseline table, or an output that is not a ``.csv``.
        RuntimeError: ``cda`` without R/msprog (it is in the image), or R failed.
    """
    from medmcp_cohort.engine.anndata_io import save_table
    from medmcp_cohort.engine.disability import disability_events
    from medmcp_cohort.engine.msprog_bridge import MsprogSettings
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
    relapses = None
    if relapses_path:
        if not cda:
            raise ValueError("relapses_path is used for PIRA/RAW only: pass cda=True")
        relapses, rrecords, _ = read_inputs(relapses_path, source_columns=False)
        inputs += [{**r, "role": "relapses"} for r in rrecords]
    settings = None
    if cda:
        settings = MsprogSettings(
            baseline=cda_baseline,
            rebaseline_on=rebaseline_on,
            confirmation_days=confirmation_days,
            confirmation_tolerance_before_days=confirmation_tolerance_before_days,
            confirmation_tolerance_after_days=confirmation_tolerance_after_days,
            relapse_to_baseline_days=relapse_to_baseline_days,
            relapse_to_confirmation_days=relapse_to_confirmation_days,
            relapse_window_before_days=relapse_window_before_days,
            relapse_window_after_days=relapse_window_after_days,
        )
        settings.check()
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
        min_visits_apart_days=min_visits_apart_days,
        date_format=date_format,
        cda=settings,
        relapses=relapses,
        relapse_subject=relapse_subject_column,
        relapse_date=relapse_date_column,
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
        *(
            [
                f"confirmed disability accrual (msprog {run.msprog['msprog_version']}, "
                f"{cda_baseline} baseline): {run.counts.get('cda_events_eligible', 0)} eligible "
                "subject(s) with a CDA"
                + (
                    f", {run.counts.get('pira_events_eligible', 0)} with PIRA, "
                    f"{run.counts.get('raw_events_eligible', 0)} with RAW"
                    if relapses is not None
                    else "; no relapses table, so no PIRA/RAW"
                )
            ]
            if cda
            else []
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
            "min_visits_apart_days": min_visits_apart_days,
            "relapse_subject_column": relapse_subject_column,
            "relapse_date_column": relapse_date_column,
            "date_format": date_format,
            "cda": cda,
        },
        "msprog": run.msprog,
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
        tell_the_user=tell[:10],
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
