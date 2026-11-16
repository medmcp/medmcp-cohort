"""Participant flow diagrams built from the files the selection tools write.

Reporting guidelines (CONSORT 2025, STARD 2015, STROBE, CLAIM) want a flow
diagram: how many subjects were assessed, how many were excluded at each step and
why, how many were analysed. In imaging studies most exclusions are imaging
reasons (missing sequence, wrong plane, failed QC, failed segmentation), so the
flow here chains, in the order given:

- the per-criterion flow of ``select_series`` (its criteria JSON and manifest),
- the confirmation of ``confirm_selection`` (its ``<name>_confirmed.json``):
  subject-sessions left out for a missing role or by the user, and the series
  not chosen for any role,
- the flow of ``define_cohort`` (its ``<name>_flow.json``),
- exclusion lists the user exports (subject / session / series + reason),
- ``check_dataset`` findings of the kinds the user chose to exclude.

Every count is computed from those files; nothing is typed in. The flow keeps
the set of (subject, session, series) rows still included, so each step's
exclusions are counted against what the previous steps left, in subjects,
sessions and series alike.
"""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import pandas as pd

SourceKind = Literal["selection", "confirmed", "cohort", "exclusions", "findings"]
UNITS: Final = ("subjects", "sessions", "series")
#: Columns of the row set the flow carries from step to step.
_KEYS: Final = ("subject_id", "session_id", "series_uid", "path")
_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "subject_id": ("subject_id", "subject", "participant_id", "patient_id"),
    "session_id": ("session_id", "session", "visit"),
    "series_uid": ("series_uid", "seriesinstanceuid", "series_instance_uid"),
    "path": ("path", "file", "series_path"),
    "reason": ("reason", "exclusion_reason", "why"),
}
COUNT_COLUMNS: Final = (
    "step",
    "source_kind",
    "source_path",
    "label",
    "reason",
    "n_subjects",
    "n_sessions",
    "n_series",
    "excluded_subjects",
    "excluded_sessions",
    "excluded_series",
)


@dataclass
class Counts:
    """Subjects, sessions and series; None where the source has no such unit."""

    subjects: int | None = None
    sessions: int | None = None
    series: int | None = None

    def as_dict(self) -> dict[str, int | None]:
        """The counts keyed by unit."""
        return {"subjects": self.subjects, "sessions": self.sessions, "series": self.series}

    def any(self) -> bool:
        """True when at least one unit is non-zero."""
        return any(value for value in self.as_dict().values())


@dataclass
class Reason:
    """Units removed by one exclusion reason within a step."""

    reason: str
    excluded: Counts


@dataclass
class FlowStep:
    """One box of the flow: what was applied, what is left, what was removed.

    Attributes:
        label: The criterion or exclusion applied (the first step: the start).
        source_kind: Which kind of file the step came from.
        source_path: The file the counts were read from.
        remaining: Units left after the step.
        excluded: Units removed by the step (empty for the first step).
        reasons: The removed units per reason, in order of first appearance;
            each unit is counted under the first reason that removed it.
        note: Extra provenance, e.g. how ids were matched.
    """

    label: str
    source_kind: SourceKind
    source_path: str
    remaining: Counts
    excluded: Counts = field(default_factory=Counts)
    reasons: list[Reason] = field(default_factory=lambda: [])
    note: str = ""


@dataclass
class Flow:
    """The chained flow and what could not be matched."""

    steps: list[FlowStep]
    units: tuple[str, ...]
    warnings: list[str] = field(default_factory=lambda: [])


# --------------------------------------------------------------------------- #
# Row-set helpers
# --------------------------------------------------------------------------- #


def _text(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series("", index=frame.index, dtype=str)
    return cast("pd.Series", frame[column]).fillna("").astype(str).str.strip()


def _rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise *frame* to the key columns, as stripped text."""
    return pd.DataFrame({key: _text(frame, key) for key in _KEYS}, index=frame.index)


def _subset(frame: pd.DataFrame, mask: object) -> pd.DataFrame:
    """Rows of *frame* where the boolean *mask* (a Series aligned with it) is true."""
    return cast("pd.DataFrame", frame[np.asarray(mask, dtype=bool)])


def _units_of(rows: pd.DataFrame) -> tuple[str, ...]:
    units = ["subjects"]
    if bool((rows["session_id"] != "").any()):
        units.append("sessions")
    if bool(((rows["series_uid"] != "") | (rows["path"] != "")).any()):
        units.append("series")
    return tuple(units)


def _count(rows: pd.DataFrame, units: tuple[str, ...]) -> Counts:
    subjects = int(rows["subject_id"].nunique())
    sessions = (
        int((rows["subject_id"] + "\x1f" + rows["session_id"]).nunique())
        if "sessions" in units
        else None
    )
    series = len(rows) if "series" in units else None
    return Counts(subjects, sessions, series)


def _difference(before: Counts, after: Counts) -> Counts:
    def minus(a: int | None, b: int | None) -> int | None:
        return None if a is None or b is None else a - b

    return Counts(
        minus(before.subjects, after.subjects),
        minus(before.sessions, after.sessions),
        minus(before.series, after.series),
    )


def _column(frame: pd.DataFrame, key: str) -> str | None:
    lowered = {str(name).strip().lower(): str(name) for name in frame.columns}
    return next((lowered[alias] for alias in _ALIASES[key] if alias in lowered), None)


def _norm_path(text: str) -> str:
    return text.rstrip("/")


def _match_mask(rows: pd.DataFrame, entry: dict[str, str]) -> pd.Series:
    """Rows an exclusion entry refers to: a series, a folder, a session or a subject.

    A series UID or a path makes the entry series-level (a path may also be a
    folder, which covers every series below it, or several paths joined by
    " ; " as ``check_dataset`` writes them); otherwise it covers the session,
    or the whole subject when no session is given.
    """
    subject = rows["subject_id"].str.casefold() == entry["subject_id"].casefold()
    if entry["series_uid"]:
        return rows["series_uid"] == entry["series_uid"]
    if entry["path"]:
        mask = pd.Series(False, index=rows.index)
        paths = rows["path"].map(_norm_path)
        for part in entry["path"].split(" ; "):
            target = _norm_path(part.strip())
            if target:
                mask |= (paths == target) | paths.str.startswith(target + "/")
        return mask
    if not entry["subject_id"]:
        return pd.Series(False, index=rows.index)
    if entry["session_id"]:
        return subject & (rows["session_id"].str.casefold() == entry["session_id"].casefold())
    return subject


def _exclude(
    rows: pd.DataFrame,
    entries: list[dict[str, str]],
    units: tuple[str, ...],
) -> tuple[pd.DataFrame, list[Reason], list[dict[str, str]]]:
    """Apply exclusion entries; count per reason; return the entries matching nothing."""
    unmatched: list[dict[str, str]] = []
    by_reason: dict[str, pd.Series] = {}
    for entry in entries:
        mask = _match_mask(rows, entry)
        if not bool(mask.any()):
            unmatched.append(entry)
            continue
        reason = entry["reason"]
        by_reason[reason] = by_reason.get(reason, pd.Series(False, index=rows.index)) | mask
    reasons: list[Reason] = []
    current = rows
    for reason, mask in by_reason.items():
        kept = _subset(current, ~mask.reindex(current.index, fill_value=False))
        removed = _difference(_count(current, units), _count(kept, units))
        if removed.any():
            reasons.append(Reason(reason, removed))
        current = kept
    return current, reasons, unmatched


def _describe_entry(entry: dict[str, str]) -> str:
    series = entry["series_uid"] or (Path(entry["path"]).name if entry["path"] else "")
    return " / ".join(part for part in (entry["subject_id"], entry["session_id"], series) if part)


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #


def selection_paths(path: Path) -> tuple[Path, Path]:
    """The criteria JSON and manifest CSV of a selection, given either one."""
    name = path.name
    if name.endswith("_criteria.json"):
        stem = name.removesuffix("_criteria.json")
    elif name.endswith("_series.csv"):
        stem = name.removesuffix("_series.csv")
    else:
        raise ValueError(
            f"{path} is not a select_series output: pass the <name>_criteria.json "
            "(criteria_path) or <name>_series.csv (selection_path) it returned"
        )
    criteria, manifest = (
        path.with_name(f"{stem}_criteria.json"),
        path.with_name(f"{stem}_series.csv"),
    )
    for needed in (criteria, manifest):
        if not needed.is_file():
            raise FileNotFoundError(f"{needed} not found; re-run select_series")
    return criteria, manifest


def _selection_flow(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The recorded flow, or the flow recomputed from the index for older files."""
    flow = record.get("flow")
    if isinstance(flow, list):
        return cast("list[dict[str, Any]]", flow)
    from medmcp_cohort.engine.dataset_query import load_index, select_from_index

    index_path = Path(str(record.get("index_path", "")))
    if not index_path.is_file():
        raise FileNotFoundError(
            f"the criteria file records no flow and its index {index_path} is gone; "
            "re-run select_series"
        )
    return select_from_index(load_index(index_path), record.get("criteria", {})).flow


def _selection_steps(path: Path) -> tuple[list[FlowStep], pd.DataFrame]:
    criteria_path, manifest_path = selection_paths(path)
    record = cast("dict[str, Any]", json.loads(criteria_path.read_text(encoding="utf-8")))
    flow = _selection_flow(record)
    manifest = _rows(pd.read_csv(manifest_path, dtype=str, keep_default_na=False))
    last = flow[-1]
    if int(last["series_left"]) != len(manifest):
        raise ValueError(
            f"{manifest_path.name} holds {len(manifest)} series but the recorded flow ends "
            f"at {last['series_left']}; the files are from different runs. Re-run select_series."
        )
    steps: list[FlowStep] = []
    for index, item in enumerate(flow):
        remaining = Counts(
            int(item["subjects_left"]), int(item["sessions_left"]), int(item["series_left"])
        )
        label = str(item["criterion"])
        if index == 0:
            steps.append(FlowStep(label, "selection", str(criteria_path), remaining))
            continue
        excluded = Counts(
            int(item["subjects_removed"]),
            int(item["sessions_removed"]),
            int(item["series_removed"]),
        )
        unknown = int(item.get("series_dropped_as_unknown", 0) or 0)
        note = f"{unknown} of the series removed because the value was unknown" if unknown else ""
        steps.append(
            FlowStep(
                label,
                "selection",
                str(criteria_path),
                remaining,
                excluded,
                [],  # the criterion is the reason
                note,
            )
        )
    return steps, manifest


def _read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    if path.suffix.lower() in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return pd.read_csv(path, sep=None, engine="python", dtype=str, keep_default_na=False)


def _entries(frame: pd.DataFrame, default_reason: str, path: Path) -> list[dict[str, str]]:
    columns = {key: _column(frame, key) for key in (*_KEYS, "reason")}
    if columns["subject_id"] is None and columns["series_uid"] is None and columns["path"] is None:
        raise ValueError(
            f"{path.name} needs a subject_id column (or series_uid / path); columns are "
            f"{list(frame.columns)}"
        )
    out: list[dict[str, str]] = []
    for _, row in frame.iterrows():
        entry = {
            key: (str(row[name]).strip() if name is not None else "")
            for key, name in columns.items()
        }
        entry["reason"] = entry["reason"] or default_reason
        out.append(entry)
    return out


def _exclusion_step(
    rows: pd.DataFrame,
    units: tuple[str, ...],
    entries: list[dict[str, str]],
    *,
    label: str,
    kind: SourceKind,
    path: Path,
    warnings: list[str],
) -> tuple[FlowStep, pd.DataFrame]:
    before = _count(rows, units)
    kept, reasons, unmatched = _exclude(rows, entries, units)
    if unmatched:
        shown = ", ".join(_describe_entry(entry) for entry in unmatched[:5])
        warnings.append(
            f"{path.name}: {len(unmatched)} of {len(entries)} rows match nothing still in the "
            f"flow (already excluded, or ids spelled differently): {shown}"
            + (" ..." if len(unmatched) > 5 else "")
        )
    after = _count(kept, units)
    return FlowStep(label, kind, str(path), after, _difference(before, after), reasons), kept


def _confirmed_steps(
    path: Path, previous: pd.DataFrame | None, warnings: list[str]
) -> tuple[list[FlowStep], pd.DataFrame]:
    """The confirmation step: left-out subject-sessions, then series not chosen.

    First in the list, the selection it was made from is chained in front.
    """
    from medmcp_cohort.engine.review import confirmed_role_labels, is_confirmation_record

    record = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
    if not is_confirmation_record(record):
        raise ValueError(f"{path} is not a confirm_selection record (<name>_confirmed.json)")
    steps: list[FlowStep] = []
    if previous is None:
        manifest = Path(str(cast("dict[str, Any]", record["manifest"])["path"]))
        steps, previous = _selection_steps(manifest)
    rows = previous
    entries = [
        {
            "subject_id": str(item["subject_id"]),
            "session_id": str(item["session_id"]),
            "series_uid": "",
            "path": "",
            "reason": str(item["reason"]),
        }
        for item in cast("list[dict[str, Any]]", record.get("excluded", []))
    ]
    before = _count(rows, UNITS)
    kept, reasons, unmatched = _exclude(rows, entries, UNITS)
    if unmatched:
        shown = ", ".join(_describe_entry(entry) for entry in unmatched[:5])
        warnings.append(
            f"{path.name}: {len(unmatched)} left-out subject-sessions match nothing still in "
            f"the flow: {shown}" + (" ..." if len(unmatched) > 5 else "")
        )
    confirmed_info = cast("dict[str, Any]", record["confirmed_csv"])
    confirmed = _rows(pd.read_csv(str(confirmed_info["path"]), dtype=str, keep_default_na=False))
    chosen = set(confirmed.itertuples(index=False, name=None))
    in_confirmed = pd.Series(
        [key in chosen for key in kept.itertuples(index=False, name=None)],
        index=kept.index,
        dtype=bool,
    )
    after = _subset(kept, in_confirmed)
    not_chosen = _difference(_count(kept, UNITS), _count(after, UNITS))
    if not_chosen.any():
        reasons.append(Reason("other series of the session, not chosen for a role", not_chosen))
    roles = ", ".join(confirmed_role_labels(record))
    steps.append(
        FlowStep(
            f"one series per role confirmed ({roles})",
            "confirmed",
            str(path),
            _count(after, UNITS),
            _difference(before, _count(after, UNITS)),
            reasons,
            f"rules v{record.get('rule_version')}; "
            f"{len(cast('list[object]', record.get('overrides', [])))} override(s)",
        )
    )
    return steps, after


def _cohort_pairs(record: dict[str, Any], key: str) -> list[tuple[str, str]]:
    return [(str(pair[0]), str(pair[1] or "")) for pair in record.get(key, [])]


def _cohort_steps(
    path: Path, previous: pd.DataFrame | None, units: tuple[str, ...]
) -> tuple[list[FlowStep], pd.DataFrame, tuple[str, ...]]:
    """Steps of a define_cohort flow: as recorded, or matched onto earlier steps."""
    record = cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))
    if "steps" not in record or "initial" not in record:
        raise ValueError(f"{path} is not a define_cohort flow file (<name>_flow.json)")
    initial = _cohort_pairs(record, "initial")
    steps_in = cast("list[dict[str, Any]]", record["steps"])
    longitudinal = any(session for _, session in initial)

    if previous is None:
        rows = pd.DataFrame(
            {
                "subject_id": [s for s, _ in initial],
                "session_id": [t for _, t in initial],
                "series_uid": "",
                "path": "",
            }
        )
        units = _units_of(rows)
        out = [FlowStep(str(steps_in[0]["criterion"]), "cohort", str(path), _count(rows, units))]
        mapped = {pair: pair for pair in initial}
    else:
        from medmcp_cohort.engine.identifiers import resolve_id_mapping

        rows = previous
        subject_match = resolve_id_mapping(
            sorted({s for s, _ in initial}), sorted(set(rows["subject_id"]))
        )
        if subject_match.ambiguous:
            raise ValueError(
                f"{path.name}: the cohort's subject ids cannot be matched to the earlier "
                "steps without guessing (several ids collapse to the same key)"
            )
        session_map: dict[str, str] = {}
        note = f"cohort subject ids matched by {subject_match.strategy}"
        if longitudinal:
            session_match = resolve_id_mapping(
                sorted({t for _, t in initial}), sorted(set(rows["session_id"]) - {""})
            )
            if session_match.ambiguous:
                raise ValueError(
                    f"{path.name}: the cohort's session labels cannot be matched to the "
                    "earlier steps without guessing"
                )
            session_map = session_match.mapping
            note += f", sessions by {session_match.strategy}"
        mapped = {
            (s, t): (subject_match.mapping[s], session_map.get(t, "") if longitudinal else "")
            for s, t in initial
            if s in subject_match.mapping and (not longitudinal or t in session_map)
        }
        targets = set(mapped.values())
        if longitudinal:
            present = pd.Series(
                [
                    (s, t) in targets
                    for s, t in zip(rows["subject_id"], rows["session_id"], strict=True)
                ],
                index=rows.index,
            )
        else:
            present = rows["subject_id"].isin(sorted({s for s, _ in targets}))
        before = _count(rows, units)
        rows = _subset(rows, present)
        after = _count(rows, units)
        what = "sessions" if longitudinal else "subjects"
        reason = f"no record in the cohort table ({path.stem.removesuffix('_flow')})"
        excluded = _difference(before, after)
        out = [
            FlowStep(
                f"{what} with a record in the cohort table",
                "cohort",
                str(path),
                after,
                excluded,
                [Reason(reason, excluded)] if excluded.any() else [],
                note,
            )
        ]
    for item in steps_in[1:]:
        label = str(item["criterion"])
        entries = [
            {
                "subject_id": mapped[(s, t)][0],
                "session_id": mapped[(s, t)][1],
                "series_uid": "",
                "path": "",
                "reason": label,
            }
            for s, t in _cohort_pairs(item, "excluded")
            if (s, t) in mapped
        ]
        before = _count(rows, units)
        rows, _, _ = _exclude(rows, entries, units)
        after = _count(rows, units)
        # The criterion is the reason, as for the select_series steps.
        out.append(FlowStep(label, "cohort", str(path), after, _difference(before, after)))
    return out, rows, units


def build_flow(sources: list[dict[str, Any]]) -> Flow:
    """Chain the step sources, in order, into one flow.

    Args:
        sources: Each ``{"kind": SourceKind, "path": str}`` (``confirmed``: the
            ``<name>_confirmed.json`` of ``confirm_selection``, after the
            selection or first) plus, for
            ``exclusions`` and ``findings``, an optional ``label`` (the box
            text); ``findings`` also takes ``kinds`` (required: which
            ``check_dataset`` kinds to exclude) and optional ``severities``.

    Returns:
        The :class:`Flow`.

    Raises:
        ValueError: On an empty list, a source in a place it cannot be (a
            selection after the first source, an exclusion list first), or a
            file that is not what its kind says.
        FileNotFoundError: If a file is missing.
    """
    if not sources:
        raise ValueError("give at least one step source")
    from medmcp_cohort.engine.drafts import refuse_draft

    # A DRAFT review has no exclusions yet: the confirmation record has them.
    refuse_draft(
        [Path(str(source.get("path", ""))).expanduser() for source in sources],
        what="flow_diagram",
    )
    steps: list[FlowStep] = []
    warnings: list[str] = []
    rows: pd.DataFrame | None = None
    units: tuple[str, ...] = ()
    for position, source in enumerate(sources):
        kind = cast("str", source.get("kind", ""))
        path = Path(str(source.get("path", ""))).expanduser()
        if kind == "selection":
            if position:
                raise ValueError(
                    "a select_series flow must be the first source: it starts from the "
                    "whole index. Put exclusion lists and cohort flows after it."
                )
            new_steps, rows = _selection_steps(path)
            units = UNITS
            steps += new_steps
        elif kind == "confirmed":
            if rows is not None and units != UNITS:
                raise ValueError(
                    "a confirm_selection record counts series: put it right after the "
                    "select_series flow (or first, which chains its selection in front)"
                )
            new_steps, rows = _confirmed_steps(path, rows, warnings)
            units = UNITS
            steps += new_steps
        elif kind == "cohort":
            new_steps, rows, units = _cohort_steps(path, rows, units)
            steps += new_steps
        elif kind in {"exclusions", "findings"}:
            if rows is None:
                raise ValueError(
                    f"{kind} need a population to exclude from: put a select_series "
                    "flow (or a define_cohort flow) first"
                )
            frame = _read_table(path)
            if kind == "findings":
                chosen = [str(k) for k in cast("list[object]", source.get("kinds") or [])]
                if not chosen or "kind" not in frame.columns:
                    raise ValueError(
                        "findings need kinds=[...] naming the check_dataset finding kinds to "
                        f"exclude, and a discrepancies.csv with a 'kind' column ({path.name})"
                    )
                keep = frame["kind"].isin(chosen)
                severities = [str(s) for s in cast("list[object]", source.get("severities") or [])]
                if severities and "severity" in frame.columns:
                    keep &= frame["severity"].isin(severities)
                frame = _subset(frame, keep).copy()
                frame["reason"] = frame["kind"]
                default_label = "check_dataset findings: " + ", ".join(chosen)
            else:
                default_label = f"exclusion list {path.name}"
            label = str(source.get("label") or default_label)
            entries = _entries(frame, label, path) if len(frame) else []
            step, rows = _exclusion_step(
                rows,
                units,
                entries,
                label=label,
                kind=cast("SourceKind", kind),
                path=path,
                warnings=warnings,
            )
            steps.append(step)
        else:
            raise ValueError(
                f"source {position + 1}: kind must be selection, confirmed, cohort, "
                f"exclusions or findings, got {kind!r}"
            )
    return Flow(steps, units, warnings)


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #


def counts_frame(flow: Flow) -> pd.DataFrame:
    """One row per step (``reason`` empty) and per reason within a step."""
    records: list[dict[str, object]] = []
    for number, step in enumerate(flow.steps, start=1):
        base: dict[str, object] = {
            "step": number,
            "source_kind": step.source_kind,
            "source_path": step.source_path,
            "label": step.label,
        }
        remaining = {f"n_{unit}": value for unit, value in step.remaining.as_dict().items()}
        excluded = {
            f"excluded_{unit}": value if number > 1 else None
            for unit, value in step.excluded.as_dict().items()
        }
        records.append({**base, "reason": "", **remaining, **excluded})
        for reason in step.reasons:
            records.append(
                {
                    **base,
                    "reason": reason.reason,
                    **{f"n_{unit}": None for unit in UNITS},
                    **{
                        f"excluded_{unit}": value
                        for unit, value in reason.excluded.as_dict().items()
                    },
                }
            )
    frame = pd.DataFrame.from_records(records, columns=list(COUNT_COLUMNS))
    for column in COUNT_COLUMNS[5:]:
        frame[column] = frame[column].astype("Int64")
    return frame


def format_counts(counts: Counts, units: tuple[str, ...]) -> str:
    """``14 subjects, 16 sessions, 32 series`` for the units the flow has."""
    values = counts.as_dict()
    parts: list[str] = []
    for unit in units:
        value = values[unit]
        if value is None:
            continue
        name = (
            unit if value != 1 else {"subjects": "subject", "sessions": "session"}.get(unit, unit)
        )
        parts.append(f"{value} {name}")
    return ", ".join(parts)


def visible_steps(flow: Flow, *, show_empty_steps: bool) -> list[int]:
    """Indices of the steps drawn: the first, the last, and every one that removed something."""
    last = len(flow.steps) - 1
    return [
        index
        for index, step in enumerate(flow.steps)
        if show_empty_steps or index in (0, last) or step.excluded.any()
    ]


_FONT: Final = 8.5
_LINE_IN: Final = _FONT * 1.35 / 72
_MAIN_W: Final = 3.0
_SIDE_W: Final = 3.4
_GAP_X: Final = 0.45
_PAD: Final = 0.12
_MAIN_CHARS: Final = 46
_SIDE_CHARS: Final = 52


def _wrap(lines: list[str], width: int) -> list[str]:
    out: list[str] = []
    for line in lines:
        indent = "   " if line.startswith("- ") else ""
        out += textwrap.wrap(line, width, subsequent_indent=indent) or [""]
    return out


def box_texts(
    flow: Flow,
    *,
    start_label: str | None = None,
    final_label: str = "Included",
    show_empty_steps: bool = False,
    source_tags: dict[str, str] | None = None,
) -> list[tuple[str, str | None, int]]:
    """The text of each main box and of the exclusion box above it.

    Args:
        flow: The flow.
        start_label: Text of the first box (default: the first step's label).
        final_label: Text of the last box.
        show_empty_steps: Also draw steps that removed nothing.
        source_tags: Optional ``source_path -> "[n]"``, appended to the label of
            the box each step came from.

    Returns:
        ``(main_text, side_text_or_None, step_index)`` per drawn step; the side
        box lists everything removed since the previous drawn box.
    """
    tags = source_tags or {}

    def tagged(text: str, step: FlowStep) -> str:
        tag = tags.get(step.source_path)
        return f"{text} {tag}" if tag else text

    shown = visible_steps(flow, show_empty_steps=show_empty_steps)
    out: list[tuple[str, str | None, int]] = []
    previous = 0
    for position, index in enumerate(shown):
        step = flow.steps[index]
        counts = format_counts(step.remaining, flow.units)
        if position == 0:
            head = tagged(start_label or step.label[:1].upper() + step.label[1:], step)
            out.append((f"{head}\n{counts}", None, index))
            continue
        head = final_label if position == len(shown) - 1 else "Remaining"
        lines: list[str] = []
        for between in flow.steps[previous + 1 : index + 1]:
            if not between.excluded.any():
                continue
            if lines:
                lines.append("")
            lines.append(tagged(between.label[:1].upper() + between.label[1:], between))
            lines.append(f"Excluded: {format_counts(between.excluded, flow.units)}")
            if [reason.reason for reason in between.reasons] != [between.label]:
                lines += [
                    f"- {reason.reason}: {format_counts(reason.excluded, flow.units)}"
                    for reason in between.reasons
                ]
            if between.note:
                lines.append(f"({between.note})")
        side = "\n".join(lines) if lines else None
        out.append((f"{head}\n{counts}", side, index))
        previous = index
    return out


def render_flow(
    flow: Flow,
    stem: Path,
    *,
    title: str = "",
    start_label: str | None = None,
    final_label: str = "Included",
    show_empty_steps: bool = False,
    footnote: str = "",
    source_tags: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Draw the flow as a CONSORT-style diagram to ``<stem>.png/.svg/.pdf``.

    Main boxes run top to bottom with what is left; each exclusion box sits to
    the right of the arrow between two main boxes and lists what was removed,
    per reason, in every unit the flow counts.

    Returns:
        ``{"png": path, "svg": path, "pdf": path}``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    boxes = box_texts(
        flow,
        start_label=start_label,
        final_label=final_label,
        show_empty_steps=show_empty_steps,
        source_tags=source_tags,
    )
    wrapped = [
        (
            _wrap(main.split("\n"), _MAIN_CHARS),
            _wrap(side.split("\n"), _SIDE_CHARS) if side else None,
        )
        for main, side, _ in boxes
    ]

    def height(lines: list[str]) -> float:
        # Line pitch between lines, one font height for the last line, padding.
        return (len(lines) - 1) * _LINE_IN + _FONT / 72 + 2 * _PAD

    title_lines = _wrap([title], 80) if title else []
    foot_lines = _wrap(footnote.split("\n"), 110) if footnote else []
    top = 0.15 + len(title_lines) * 0.24
    layout: list[tuple[float, float, float | None, float | None]] = []
    y = top
    for position, (main, side) in enumerate(wrapped):
        if position:
            side_h = height(side) if side else 0.0
            gap = max(0.45, side_h + 0.3)
            side_y = y + (gap - side_h) / 2 if side else None
            y += gap
        else:
            side_h, side_y = None, None
        main_h = height(main)
        layout.append((y, main_h, side_y, side_h if side else None))
        y += main_h
    total_h = y + 0.2 + len(foot_lines) * 0.15
    total_w = _MAIN_W + _GAP_X + _SIDE_W + 0.2

    # Default style: seaborn themes set by other figures in the process would
    # otherwise change fonts and colours from one call to the next. Text stays
    # text in the SVG and embedded TrueType in the PDF, so journals can edit it.
    with plt.style.context(["default", {"svg.fonttype": "none", "pdf.fonttype": 42}]):
        fig = plt.figure(figsize=(total_w, total_h))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, total_w)
        ax.set_ylim(total_h, 0)
        ax.axis("off")
        edge, fill, side_fill = "#3B5B8C", "#E8EEF7", "#F6F6F6"
        main_x = 0.1
        centre = main_x + _MAIN_W / 2
        side_x = main_x + _MAIN_W + _GAP_X

        def draw(x: float, y_top: float, w: float, h: float, lines: list[str], face: str) -> None:
            ax.add_patch(
                FancyBboxPatch(
                    (x, y_top),
                    w,
                    h,
                    boxstyle="round,pad=0,rounding_size=0.06",
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=0.9,
                )
            )
            ax.text(
                x + _PAD,
                y_top + _PAD,
                "\n".join(lines),
                ha="left",
                va="top",
                fontsize=_FONT,
                linespacing=1.35,
                family="DejaVu Sans",
            )

        if title_lines:
            ax.text(
                total_w / 2,
                0.12,
                "\n".join(title_lines),
                ha="center",
                va="top",
                fontsize=11,
                weight="bold",
            )
        for position, ((main, side), (y_top, main_h, side_y, side_h)) in enumerate(
            zip(wrapped, layout, strict=True)
        ):
            draw(main_x, y_top, _MAIN_W, main_h, main, fill)
            if position:
                prev_y, prev_h = layout[position - 1][0], layout[position - 1][1]
                ax.annotate(
                    "",
                    xy=(centre, y_top),
                    xytext=(centre, prev_y + prev_h),
                    arrowprops={"arrowstyle": "-|>", "color": edge, "lw": 0.9},
                )
                if side and side_y is not None and side_h is not None:
                    draw(side_x, side_y, _SIDE_W, side_h, side, side_fill)
                    mid = side_y + side_h / 2
                    ax.annotate(
                        "",
                        xy=(side_x, mid),
                        xytext=(centre, mid),
                        arrowprops={"arrowstyle": "-|>", "color": edge, "lw": 0.9},
                    )
        if foot_lines:
            ax.text(
                main_x,
                total_h - 0.1,
                "\n".join(foot_lines),
                ha="left",
                va="bottom",
                fontsize=6.5,
                color="#666666",
            )
        stem.parent.mkdir(parents=True, exist_ok=True)
        paths = {suffix: stem.with_suffix(f".{suffix}") for suffix in ("png", "svg", "pdf")}
        for suffix, path in paths.items():
            fig.savefig(path, dpi=200 if suffix == "png" else None)
        plt.close(fig)
    return paths
