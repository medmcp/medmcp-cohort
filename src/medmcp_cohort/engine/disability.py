"""Per-subject disability follow-up from a long EDSS visits table.

Plain data handling, no statistics: from one row per visit (subject, date, EDSS)
and a baseline date per subject (e.g. the baseline MRI), it finds the baseline
visit (nearest the baseline date within a window, through
:func:`~medmcp_cohort.engine.date_match.match_by_date`), counts the follow-up
visits after it, measures the follow-up span and the largest gap between
consecutive visits, and finds the first follow-up visit with EDSS at or above a
milestone (e.g. 6.0). Time is counted from the baseline date; a subject without
the milestone is censored at the last follow-up visit. The result is one row per
subject, ready for a survival model (``time_days`` and ``event``).

Confirmed disability accrual (CDA) with fixed or roving baseline and its PIRA/RAW
type come from the R package msprog (:mod:`~medmcp_cohort.engine.msprog_bridge`),
run on the baseline visit and the follow-up visits of each subject.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, cast

import numpy as np
import pandas as pd

from medmcp_cohort.engine.date_match import match_by_date, time_axis
from medmcp_cohort.engine.msprog_bridge import MsprogSettings, run_msprog

DAYS_PER_YEAR = 365.25


@dataclass
class DisabilityRun:
    """The per-subject table and what was dropped or flagged on the way."""

    frame: pd.DataFrame
    notes: list[str] = field(default_factory=lambda: list[str]())
    counts: dict[str, int] = field(default_factory=lambda: dict[str, int]())
    msprog: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())


def _clean_visits(
    visits: pd.DataFrame, subject: str, date: str, edss: str, date_format: str | None
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Visits with a subject, a readable date and an EDSS in 0-10; one per subject and day."""
    notes: list[str] = []
    counts: dict[str, int] = {"visit_rows": len(visits)}
    when, axis = time_axis(cast("pd.Series", visits[date]), date_format=date_format)
    if axis != "date":
        raise ValueError(f"{date!r} holds numbers, not dates; give dates (or date_format)")
    score = pd.to_numeric(visits[edss], errors="coerce")
    table = pd.DataFrame(
        {
            "subject": visits[subject].astype("string").str.strip(),
            "date": when,
            "edss": score,
        }
    )
    no_subject = table["subject"].isna() | (table["subject"] == "")
    no_date = table["date"].isna() & ~no_subject
    no_edss = table["edss"].isna() & ~no_subject & ~no_date
    out_of_range = ~table["edss"].between(0, 10) & table["edss"].notna() & ~no_subject & ~no_date
    for label, mask, why in (
        ("no_subject", no_subject, f"no {subject!r}"),
        ("no_date", no_date, f"no readable {date!r}"),
        ("no_edss", no_edss, f"no EDSS in {edss!r}"),
        ("edss_out_of_range", out_of_range, "an EDSS outside 0-10"),
    ):
        counts[label] = int(mask.sum())
        if counts[label]:
            notes.append(f"{counts[label]} visit row(s) with {why} were left out")
    table = table.loc[~(no_subject | no_date | no_edss | out_of_range)]
    same_day = table.duplicated(subset=["subject", "date"], keep="first")
    counts["same_day_repeats"] = int(same_day.sum())
    if counts["same_day_repeats"]:
        notes.append(
            f"{counts['same_day_repeats']} visit row(s) repeat a subject and date; the first "
            "in file order was kept"
        )
    table = table.loc[~same_day].sort_values(["subject", "date"], kind="stable")
    counts["visits_used"] = len(table)
    return table.reset_index(drop=True), notes, counts


def disability_events(
    visits: pd.DataFrame,
    *,
    subject: str,
    date: str,
    edss: str,
    baselines: pd.DataFrame | None = None,
    baseline_subject: str | None = None,
    baseline_date: str | None = None,
    baseline_direction: str = "nearest",
    baseline_window_days: float = 90.0,
    milestone: float | None = 6.0,
    min_followup_visits: int = 0,
    max_gap_days: float | None = None,
    min_followup_days: float | None = None,
    min_visits_apart_days: float | None = None,
    date_format: str | None = None,
    cda: MsprogSettings | None = None,
    relapses: pd.DataFrame | None = None,
    relapse_subject: str | None = None,
    relapse_date: str | None = None,
) -> DisabilityRun:
    """One row per subject: baseline EDSS, visit pattern, first milestone or censoring.

    Args:
        visits: One row per EDSS assessment.
        subject: Subject column of *visits* (and of *baselines* unless
            *baseline_subject* names another).
        date: Visit date column.
        edss: EDSS column.
        baselines: One row per subject with the baseline date (e.g. the
            baseline scan); ``None`` takes each subject's first visit.
        baseline_subject: Subject column of *baselines*.
        baseline_date: Baseline date column of *baselines*.
        baseline_direction: Which visit gives the baseline EDSS: ``nearest``,
            ``before`` or ``after`` the baseline date.
        baseline_window_days: Largest distance from the baseline date to that visit.
        milestone: EDSS at or above which the event counts; ``None`` = no event.
        min_followup_visits: Eligibility: at least this many visits after the
            baseline visit.
        max_gap_days: Eligibility: no gap between consecutive visits (from the
            baseline visit on) longer than this.
        min_followup_days: Eligibility: the last follow-up visit at least this
            many days after the baseline date.
        min_visits_apart_days: Eligibility: at least two EDSS visits (the
            baseline visit or later) this many days apart.
        date_format: strptime format of the visit, baseline and relapse dates.
        cda: Settings of the confirmed disability accrual search (msprog);
            ``None`` = no CDA.
        relapses: One row per relapse (subject, onset date), for PIRA/RAW.
        relapse_subject: Subject column of *relapses* (default: *subject*).
        relapse_date: Onset date column of *relapses*.

    Returns:
        A :class:`DisabilityRun`.

    Raises:
        ValueError: Unknown columns, dates that are numbers, or a baselines table
            without its columns or with a subject twice.
    """
    for col in (subject, date, edss):
        if col not in visits.columns:
            raise ValueError(
                f"visits: unknown column {col!r}; it has: "
                f"{', '.join(map(str, visits.columns[:40]))}"
            )
    table, notes, counts = _clean_visits(visits, subject, date, edss, date_format)

    if baselines is None:
        base = table.groupby("subject", sort=True).first().reset_index()
        base = pd.DataFrame(
            {
                "subject": base["subject"],
                "baseline_date": base["date"],
                "baseline_visit_date": base["date"],
                "baseline_visit_days": 0.0,
                "baseline_edss": base["edss"],
            }
        )
        notes.append("no baseline table: each subject's first visit is the baseline")
    else:
        bsub = baseline_subject or subject
        if not baseline_date:
            raise ValueError("baselines needs baseline_date: the column with the baseline date")
        for col in (bsub, baseline_date):
            if col not in baselines.columns:
                raise ValueError(
                    f"baselines: unknown column {col!r}; it has: "
                    f"{', '.join(map(str, baselines.columns[:40]))}"
                )
        btab = pd.DataFrame(
            {
                "subject": baselines[bsub].astype("string").str.strip(),
                "baseline_date": time_axis(
                    cast("pd.Series", baselines[baseline_date]),
                    axis="date",
                    date_format=date_format,
                )[0],
            }
        )
        repeated = btab["subject"].dropna().duplicated()
        if bool(repeated.any()):
            raise ValueError(
                f"baselines has {int(repeated.sum())} subject(s) more than once; give one "
                "baseline date per subject (e.g. the earliest eligible scan)"
            )
        right = table.rename(columns={"date": "visit_date"})
        right["visit_date"] = right["visit_date"].dt.strftime("%Y-%m-%d")
        match = match_by_date(
            btab.assign(baseline_date=btab["baseline_date"].dt.strftime("%Y-%m-%d")),
            right,
            left_on=["subject"],
            right_on=["subject"],
            left_date="baseline_date",
            right_date="visit_date",
            direction=baseline_direction,
            within=baseline_window_days,
            axis="date",
            distance_column="baseline_visit_days",
        )
        notes.extend(f"baseline visit: {n}" for n in match.notes)
        base = pd.DataFrame(
            {
                "subject": btab["subject"].to_numpy(),
                "baseline_date": btab["baseline_date"].to_numpy(),
                "baseline_visit_date": pd.to_datetime(match.frame["visit_date"]).to_numpy(),
                "baseline_visit_days": match.frame["baseline_visit_days"].to_numpy(),
                "baseline_edss": pd.Series(match.frame["edss"], dtype="float64").to_numpy(),
            }
        )
        no_visits = set(base["subject"].dropna()) - set(table["subject"])
        counts["baseline_subjects_without_visits"] = len(no_visits)
        if no_visits:
            notes.append(f"{len(no_visits)} baseline subject(s) have no usable visit at all")
        extra = set(table["subject"]) - set(base["subject"].dropna())
        counts["visit_subjects_without_baseline"] = len(extra)
        if extra:
            notes.append(
                f"{len(extra)} subject(s) in the visits table have no baseline date and are "
                "not in the result"
            )

    rows: list[dict[str, Any]] = []
    analysed: list[pd.DataFrame] = []
    by_subject: dict[str, pd.DataFrame] = {
        str(k): g for k, g in table.groupby("subject", sort=False)
    }
    for rec in base.to_dict("records"):
        sid = str(rec["subject"])
        own = by_subject[sid] if sid in by_subject else table.head(0)
        b_date = pd.Timestamp(rec["baseline_date"]) if pd.notna(rec["baseline_date"]) else None
        b_visit = (
            pd.Timestamp(rec["baseline_visit_date"])
            if pd.notna(rec["baseline_visit_date"])
            else None
        )
        row: dict[str, Any] = {
            "subject": sid,
            "baseline_date": b_date,
            "baseline_visit_date": b_visit,
            "baseline_visit_days": rec["baseline_visit_days"],
            "baseline_edss": rec["baseline_edss"],
            "n_visits": len(own),
            "n_followup_visits": 0,
            "last_visit_date": None,
            "followup_days": np.nan,
            "max_gap_days": np.nan,
            "visit_span_days": np.nan,
        }
        follow = own.iloc[0:0]
        if b_visit is not None and b_date is not None:
            follow = own.loc[own["date"] > max(b_visit, b_date)]
            seq = pd.concat([pd.Series([b_visit]), follow["date"]], ignore_index=True)
            row["n_followup_visits"] = len(follow)
            row["visit_span_days"] = float((seq.max() - seq.min()).days)
            analysed.append(
                pd.concat([own.loc[own["date"] == b_visit], follow]).assign(subject=sid)
            )
            if len(follow):
                last = pd.Timestamp(follow["date"].iloc[-1])
                row["last_visit_date"] = last
                row["followup_days"] = (last - b_date).days
                row["max_gap_days"] = float(seq.diff().dt.days.max())
        if milestone is not None:
            row["milestone_at_baseline"] = int(
                pd.notna(row["baseline_edss"]) and float(row["baseline_edss"]) >= milestone
            )
            hit = follow.loc[follow["edss"] >= milestone]
            if len(hit) and b_date is not None:
                first = hit.iloc[0]
                row["event"] = 1
                row["event_date"] = pd.Timestamp(first["date"])
                row["event_edss"] = float(first["edss"])
                row["time_days"] = (pd.Timestamp(first["date"]) - b_date).days
            else:
                row["event"] = 0
                row["event_date"] = None
                row["event_edss"] = np.nan
                row["time_days"] = row["followup_days"]
            row["time_years"] = (
                row["time_days"] / DAYS_PER_YEAR if pd.notna(row["time_days"]) else np.nan
            )
        reasons: list[str] = []
        if b_date is None:
            reasons.append("no baseline date")
        elif b_visit is None:
            reasons.append(f"no EDSS visit within {baseline_window_days:g} days of baseline")
        else:
            if row["n_followup_visits"] < max(min_followup_visits, 1):
                reasons.append(f"fewer than {max(min_followup_visits, 1)} follow-up visit(s)")
            if (
                max_gap_days is not None
                and pd.notna(row["max_gap_days"])
                and (float(row["max_gap_days"]) > max_gap_days)
            ):
                reasons.append(f"a gap between visits over {max_gap_days:g} days")
            if min_followup_days is not None and not (
                pd.notna(row["followup_days"]) and float(row["followup_days"]) >= min_followup_days
            ):
                reasons.append(f"follow-up shorter than {min_followup_days:g} days")
            if min_visits_apart_days is not None and not (
                float(row["visit_span_days"]) >= min_visits_apart_days
            ):
                reasons.append(f"no two EDSS visits {min_visits_apart_days:g} days apart")
            if milestone is not None and row.get("milestone_at_baseline"):
                reasons.append(f"EDSS already at or above {milestone:g} at baseline")
        row["eligible"] = int(not reasons)
        row["excluded_reason"] = "; ".join(reasons)
        rows.append(row)

    out = pd.DataFrame(rows)
    msprog_info: dict[str, Any] = {}
    if cda is not None:
        rel = None
        if relapses is not None:
            rel, rel_notes, rel_counts = _clean_relapses(
                relapses, relapse_subject or subject, relapse_date, date_format
            )
            notes.extend(rel_notes)
            counts.update(rel_counts)
        frames = [f for f in analysed if len(f)]
        cda_visits = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame({"subject": [], "date": [], "edss": []})
        )
        run = run_msprog(
            pd.DataFrame(
                {
                    "id": cda_visits["subject"],
                    "date": cda_visits["date"],
                    "EDSS": cda_visits["edss"],
                }
            ),
            None if rel is None else pd.DataFrame({"id": rel["subject"], "date": rel["date"]}),
            cda,
        )
        out, cda_notes = _merge_cda(out, run.results, with_types=rel is not None)
        notes.extend(cda_notes)
        msprog_info = {
            "msprog_version": run.msprog_version,
            "r_version": run.r_version,
            "msprog_arguments": run.settings,
            "settings": asdict(cda),
            "pira_raw": rel is not None,
        }
        if len(out):
            for kind in ("cda", "pira", "raw"):
                if f"{kind}_event" in out.columns:
                    counts[f"{kind}_events_eligible"] = int(
                        out.loc[out["eligible"] == 1, f"{kind}_event"].sum()
                    )
    for col in out.columns:
        if col.endswith("_date"):
            out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    counts["subjects"] = len(out)
    counts["eligible"] = int(out["eligible"].sum()) if len(out) else 0
    if milestone is not None and len(out):
        counts["events_eligible"] = int(out.loc[out["eligible"] == 1, "event"].sum())
    return DisabilityRun(frame=out, notes=notes, counts=counts, msprog=msprog_info)


def _clean_relapses(
    relapses: pd.DataFrame, subject: str, date: str | None, date_format: str | None
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Relapse onsets with a subject and a readable date, one per subject and day."""
    if not date:
        raise ValueError("relapses needs relapse_date: the column with the onset date")
    for col in (subject, date):
        if col not in relapses.columns:
            raise ValueError(
                f"relapses: unknown column {col!r}; it has: "
                f"{', '.join(map(str, relapses.columns[:40]))}"
            )
    onset, _ = time_axis(cast("pd.Series", relapses[date]), axis="date", date_format=date_format)
    table = pd.DataFrame({"subject": relapses[subject].astype("string").str.strip(), "date": onset})
    bad = table["subject"].isna() | (table["subject"] == "") | table["date"].isna()
    table = table.loc[~bad].drop_duplicates()
    counts = {"relapse_rows": len(relapses), "relapses_unreadable": int(bad.sum())}
    counts["relapses_used"] = len(table)
    notes: list[str] = []
    if counts["relapses_unreadable"]:
        notes.append(
            f"{counts['relapses_unreadable']} relapse row(s) with no subject or no readable "
            f"{date!r} were left out"
        )
    return table.reset_index(drop=True), notes, counts


def _merge_cda(
    out: pd.DataFrame, results: pd.DataFrame, *, with_types: bool
) -> tuple[pd.DataFrame, list[str]]:
    """First CDA (and first PIRA, first RAW) per subject from msprog's results.

    Times are from the baseline date; without the event, the time is the
    follow-up (censored at the last visit).
    """
    notes: list[str] = []
    res = results.copy()
    res["id"] = res["id"].astype(str)
    conf_cols = [c for c in res.columns if c.startswith("conf") and c.endswith("_date")]
    worse = res.loc[res["event_type"].astype("string") == "CDW"].sort_values(["id", "nevent"])
    kinds: list[tuple[str, pd.DataFrame]] = [("cda", worse)]
    if with_types:
        cdw_type = worse["CDW_type"].astype("string")
        kinds += [("pira", worse.loc[cdw_type == "PIRA"]), ("raw", worse.loc[cdw_type == "RAW"])]
    ids = [str(v) for v in out["subject"]]
    seen = set(res["id"])
    starts: dict[str, Any] = {
        str(r["id"]): r["initial_bl_date"] for r in res.drop_duplicates("id").to_dict("records")
    }
    base = [pd.Timestamp(v) if pd.notna(v) else None for v in out["baseline_date"]]
    follow = list(out["followup_days"])
    for kind, events in kinds:
        first: dict[str, dict[str, Any]] = {
            str(r["id"]): r for r in events.drop_duplicates("id", keep="first").to_dict("records")
        }
        n_events = events.groupby("id").size().to_dict()
        event, when, days, time = [], [], [], []
        for sid, b, fu in zip(ids, base, follow, strict=True):
            rec = first.get(sid)
            if sid not in seen:
                event.append(np.nan)
                when.append(None)
                days.append(np.nan)
                time.append(np.nan)
            elif rec is None:
                event.append(0)
                when.append(None)
                days.append(np.nan)
                time.append(fu)
            else:
                d = pd.Timestamp(rec["date"])
                event.append(1)
                when.append(d)
                days.append(float((d - b).days) if b is not None else np.nan)
                time.append(days[-1])
        out[f"{kind}_event"] = event
        out[f"{kind}_date"] = when
        out[f"{kind}_days"] = days
        out[f"{kind}_time_days"] = time
        if kind == "cda":
            out["n_cda"] = [n_events.get(sid, 0) if sid in seen else np.nan for sid in ids]
            out["cda_from_edss"] = [
                first[sid]["bl_value"] if sid in first else np.nan for sid in ids
            ]
            out["cda_edss"] = [first[sid]["value"] if sid in first else np.nan for sid in ids]
            if conf_cols:
                out["cda_confirmed_date"] = [
                    first[sid][conf_cols[0]] if sid in first else None for sid in ids
                ]
            if with_types:
                out["cda_type"] = [first[sid]["CDW_type"] if sid in first else None for sid in ids]
    visit = [pd.Timestamp(v) if pd.notna(v) else None for v in out["baseline_visit_date"]]
    shifted = sum(
        1
        for sid, v in zip(ids, visit, strict=True)
        if sid in starts
        and pd.notna(starts[sid])
        and v is not None
        and pd.Timestamp(starts[sid]) != v
    )
    if shifted:
        notes.append(
            f"msprog moved the baseline of {shifted} subject(s) to a later visit (a relapse "
            "within relapse_to_baseline_days of the baseline visit)"
        )
    return out, notes
