"""Run the dataset tools on a corpus variant and compare with its ground truth.

The comparison is split into *aspects* so that one wrong label does not hide
whether subjects and visits came out right:

``crash``     no tool raised (index_dataset, check_dataset, summarize_dataset,
              select_series)
``series``    every truth series is exactly one row; no extra or merged rows
``subjects``  people map 1:1 onto subject ids, and no other subject appears
``sessions``  scan visits map 1:1 onto (subject, session), no other session
``dates``     each visit's session_date is the true date ('' when none exists)
``order``     session_index follows the true order of the visits
``labels``    the listed columns (sequence, contrast, plane, flags ...) match
``findings``  check_dataset reports the expected kinds and not the wrong ones
``reported``  every broken file is named in the index problems, the row's
              problems column or a check_dataset finding
``select``    select_series selects the expected number of series
``summary``   summarize_dataset names the clinical table that holds the dates
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import pandas as pd

from medmcp_cohort.engine.dataset_query import load_index
from medmcp_cohort.tools.dataset import (
    SeriesCriteria,
    check_dataset,
    index_dataset,
    select_series,
    summarize_dataset,
)
from tests.layouts.builders import SeriesTruth, Tree

ASPECTS: tuple[str, ...] = (
    "crash",
    "series",
    "subjects",
    "sessions",
    "dates",
    "order",
    "labels",
    "findings",
    "reported",
    "select",
    "summary",
)


@dataclass(frozen=True)
class Variant:
    """One layout variant: how to build it and what to compare.

    Attributes:
        id: Short unique name (test id).
        group: Layout family (``PACS DICOM``, ``BIDS``, ``Nested NIfTI``,
            ``Longitudinal``, ``Faults``).
        title: What the variant is, in words.
        build: Writes the files into a :class:`Tree`, recording the truth.
        order: Compare session order (multi-visit variants).
        findings_present: check_dataset kinds that must be reported.
        findings_absent: check_dataset kinds that must not be reported.
        select: ``(criteria, n_selected_series)`` pairs for select_series.
        table_named: A clinical table summarize_dataset must name for dates.
        non_root: The variant needs a non-root user (chmod 000).
        slow: Takes long enough to deserve ``-m "not slow"``.
        deep_check: Run check_dataset with ``deep_check=True`` (faults that only
            a full read of the files can find: a bad gzip CRC, NaN voxels).
    """

    id: str
    group: str
    title: str
    build: Callable[[Tree], None]
    order: bool = False
    findings_present: frozenset[str] = frozenset()
    findings_absent: frozenset[str] = frozenset()
    select: tuple[tuple[Mapping[str, object], int], ...] = ()
    table_named: str = ""
    non_root: bool = False
    slow: bool = False
    deep_check: bool = False

    def aspects(self) -> list[str]:
        """The aspects compared for this variant."""
        wanted = ["crash", "series", "subjects", "sessions", "dates", "labels"]
        if self.order:
            wanted.append("order")
        if self.findings_present or self.findings_absent:
            wanted.append("findings")
        if self.group == "Faults":
            wanted.append("reported")
        if self.select:
            wanted.append("select")
        if self.table_named:
            wanted.append("summary")
        return [aspect for aspect in ASPECTS if aspect in wanted]


@dataclass
class Outcome:
    """Result of one aspect: whether it holds, what was expected and seen."""

    ok: bool
    expected: str
    actual: str


@dataclass
class Run:
    """Everything the tools produced for one variant."""

    variant: Variant
    tree: Tree
    crashes: dict[str, str] = field(default_factory=lambda: {})
    frame: pd.DataFrame | None = None
    problems: pd.DataFrame | None = None
    findings: pd.DataFrame | None = None
    summary: dict[str, Any] | None = None
    selected: list[int | None] = field(default_factory=lambda: [])


def run_variant(variant: Variant, workdir: Path) -> Run:
    """Build *variant* under *workdir* and run the four dataset tools on it."""
    root = workdir / "data" / variant.id
    root.mkdir(parents=True, exist_ok=True)
    tree = Tree(root, variant.id)
    variant.build(tree)
    out = workdir / "work" / variant.id
    run = Run(variant, tree)
    try:
        result = index_dataset(root, out)
    except Exception as exc:  # a crash is what this corpus looks for
        run.crashes["index_dataset"] = f"{type(exc).__name__}: {exc}"
        return run
    run.frame = load_index(Path(result["index_path"]))
    problems_path = result["problems_path"]
    if problems_path:
        run.problems = pd.read_csv(problems_path, dtype=str, keep_default_na=False)
    try:
        checked = check_dataset(out, deep_check=variant.deep_check)
        run.findings = pd.read_csv(checked["discrepancies_path"], dtype=str, keep_default_na=False)
    except Exception as exc:
        run.crashes["check_dataset"] = f"{type(exc).__name__}: {exc}"
    try:
        run.summary = cast("dict[str, Any]", summarize_dataset(out))
    except Exception as exc:
        run.crashes["summarize_dataset"] = f"{type(exc).__name__}: {exc}"
    criteria: list[Mapping[str, object]] = [{}, *(c for c, _ in variant.select)]
    for number, criterion in enumerate(criteria):
        try:
            picked = select_series(out, cast("SeriesCriteria", dict(criterion)), name=f"s{number}")
            run.selected.append(int(picked["n_selected_series"]))
        except Exception as exc:
            run.crashes[f"select_series {dict(criterion)}"] = f"{type(exc).__name__}: {exc}"
            run.selected.append(None)
    return run


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #


def _rel(path: object, root: Path) -> str:
    """Path of an index row or problem relative to the dataset root."""
    text = str(path)
    for base in (str(root.resolve()), str(root)):
        if text == base:
            return ""
        if text.startswith(base + "/"):
            return text[len(base) + 1 :]
    return text


def _under(rel: str, target: str) -> bool:
    return rel == target or rel.startswith(target.rstrip("/") + "/")


def _same(expected: object, actual: object) -> bool:
    if isinstance(expected, bool):
        return (
            str(actual) in {"True", "true", "1"}
            if expected
            else str(actual)
            in {
                "False",
                "false",
                "0",
                "",
            }
        )
    if isinstance(expected, (int, float)):
        try:
            number = float(str(actual))
        except ValueError:
            return False
        return not math.isnan(number) and math.isclose(number, float(expected), rel_tol=1e-3)
    return str(expected) == str(actual)


def _shown(value: object) -> str:
    text = str(value)
    if text in {"", "nan", "<NA>", "None"}:
        return "''"
    return text


class _Matcher:
    """Index rows matched to truth series and faults."""

    def __init__(self, run: Run) -> None:
        assert run.frame is not None
        self.frame = run.frame
        self.root = run.tree.root
        self.rels = [_rel(path, self.root) for path in self.frame["path"]]
        self.of_truth: dict[int, list[int]] = {}
        self.owner: dict[int, list[int]] = {}
        for number, truth in enumerate(run.tree.truths):
            hits = self._rows(truth)
            self.of_truth[number] = hits
            for row in hits:
                self.owner.setdefault(row, []).append(number)
        self.fault_rows = {
            row
            for row, rel in enumerate(self.rels)
            for fault in run.tree.faults
            if _under(rel, fault.rel)
        }

    def _rows(self, truth: SeriesTruth) -> list[int]:
        if truth.uid:
            uids = self.frame["series_uid"].astype(str)
            return [i for i, uid in enumerate(uids) if uid == truth.uid]
        return [i for i, rel in enumerate(self.rels) if rel == truth.rel]

    def value(self, row: int, column: str) -> object:
        return cast("object", self.frame.iloc[row][column])


def _not_raw(matcher: _Matcher, row: int) -> bool:
    derived = bool(matcher.value(row, "is_derived"))
    return derived or str(matcher.value(row, "object_kind")) != "image"


def compare(run: Run) -> dict[str, Outcome]:
    """Compare a run with its truth, one :class:`Outcome` per aspect."""
    variant = run.variant
    outcomes: dict[str, Outcome] = {}
    crashed = "; ".join(f"{tool}: {error}" for tool, error in run.crashes.items())
    outcomes["crash"] = Outcome(not crashed, "no tool raises", crashed or "no crash")
    if run.frame is None:
        for aspect in variant.aspects():
            outcomes.setdefault(aspect, Outcome(False, "-", "not evaluated: index_dataset raised"))
        return outcomes
    matcher = _Matcher(run)
    truths = run.tree.truths
    raw = [i for i, truth in enumerate(truths) if truth.role == "raw"]
    considered = [i for i in range(len(matcher.frame)) if i not in matcher.fault_rows]

    # ---- series ------------------------------------------------------------
    issues: list[str] = []
    for i in raw:
        hits = matcher.of_truth[i]
        if not hits:
            issues.append(f"missing {truths[i].key}")
        elif len(hits) > 1:
            issues.append(f"{truths[i].key} split into {len(hits)} rows")
    for i, truth in enumerate(truths):
        if truth.role == "absent":
            bad = [row for row in matcher.of_truth[i] if not _not_raw(matcher, row)]
            if bad:
                issues.append(f"{truth.key} indexed as a raw image series")
    for owners in matcher.owner.values():
        if len(owners) > 1:
            issues.append("merged: " + " + ".join(truths[i].key for i in owners))
    extra = [row for row in considered if row not in matcher.owner]
    if extra:
        issues.append(
            f"{len(extra)} extra rows: " + ", ".join(matcher.rels[row] or "." for row in extra[:4])
        )
    n_absent = len(truths) - len(raw)
    outcomes["series"] = Outcome(
        not issues,
        f"{len(raw)} series" + (f" (+{n_absent} that are not raw)" if n_absent else ""),
        f"{len(matcher.frame)} rows" + (": " + "; ".join(issues) if issues else ""),
    )

    # ---- subjects ----------------------------------------------------------
    people = sorted({truths[i].person for i in raw})
    labels_of: dict[str, set[str]] = {person: set() for person in people}
    for i in raw:
        for row in matcher.of_truth[i]:
            labels_of[truths[i].person].add(str(matcher.value(row, "subject_id")))
    issues = []
    for person, labels in labels_of.items():
        if len(labels) > 1:
            issues.append(f"{person} split into {sorted(labels)}")
    owners_of: dict[str, list[str]] = {}
    for person, labels in labels_of.items():
        for label in labels:
            owners_of.setdefault(label, []).append(person)
    issues += [f"{label} holds {owners}" for label, owners in owners_of.items() if len(owners) > 1]
    seen = {str(matcher.value(row, "subject_id")) for row in considered}
    others = sorted(seen - set(owners_of))
    if others:
        issues.append(f"extra subjects {others[:4]}")
    outcomes["subjects"] = Outcome(
        not issues,
        f"{len(people)} subjects",
        f"{len(seen)} subjects" + (": " + "; ".join(issues) if issues else ""),
    )

    # ---- sessions ----------------------------------------------------------
    visits = sorted({(truths[i].person, truths[i].visit) for i in raw})
    sessions_of: dict[tuple[str, str], set[tuple[str, str]]] = {visit: set() for visit in visits}
    for i in raw:
        for row in matcher.of_truth[i]:
            sessions_of[(truths[i].person, truths[i].visit)].add(
                (str(matcher.value(row, "subject_id")), str(matcher.value(row, "session_id")))
            )
    issues = []
    for (person, visit), found in sessions_of.items():
        if len(found) > 1:
            issues.append(f"{person}/{visit} split into {sorted(s for _, s in found)}")
    holders: dict[tuple[str, str], list[str]] = {}
    for (person, visit), found in sessions_of.items():
        for session in found:
            holders.setdefault(session, []).append(f"{person}/{visit}")
    issues += [
        f"session {session[1]!r} holds {names}"
        for session, names in holders.items()
        if len(names) > 1
    ]
    index_sessions = {
        (str(matcher.value(row, "subject_id")), str(matcher.value(row, "session_id")))
        for row in considered
    }
    extra_sessions = sorted(index_sessions - set(holders))
    if extra_sessions:
        issues.append(f"extra sessions {[s for _, s in extra_sessions][:4]}")
    outcomes["sessions"] = Outcome(
        not issues,
        f"{len(visits)} visits",
        f"{len(index_sessions)} sessions" + (": " + "; ".join(issues) if issues else ""),
    )

    # ---- dates -------------------------------------------------------------
    issues = []
    expected_dates: dict[tuple[str, str], str] = {}
    for i in raw:
        expected_dates[(truths[i].person, truths[i].visit)] = truths[i].date
    for (person, visit), date in expected_dates.items():
        got = {
            str(matcher.value(row, "session_date"))
            for i in raw
            if (truths[i].person, truths[i].visit) == (person, visit)
            for row in matcher.of_truth[i]
        }
        if got and got != {date}:
            issues.append(f"{person}/{visit}: {_shown(date)} -> {', '.join(map(_shown, got))}")
    dated = sum(1 for date in expected_dates.values() if date)
    outcomes["dates"] = Outcome(
        not issues,
        f"{dated}/{len(expected_dates)} visits dated",
        "; ".join(issues[:5]) + (f" (+{len(issues) - 5})" if len(issues) > 5 else "")
        if issues
        else "all as expected",
    )

    # ---- order -------------------------------------------------------------
    issues = []
    for person in people:
        ranked: list[tuple[int, str, float]] = []
        for (who, visit), _ in sessions_of.items():
            if who != person:
                continue
            members = [i for i in raw if (truths[i].person, truths[i].visit) == (who, visit)]
            indexes = [
                float(str(matcher.value(row, "session_index")))
                for i in members
                for row in matcher.of_truth[i]
                if str(matcher.value(row, "session_index")) not in {"", "<NA>", "nan"}
            ]
            ranked.append((truths[members[0]].order, visit, min(indexes) if indexes else math.nan))
        ranked.sort()
        got = [index for _, _, index in ranked]
        if any(math.isnan(v) for v in got) or any(b <= a for a, b in pairwise(got)):
            issues.append(
                f"{person}: "
                + ", ".join(f"{visit}={'?' if math.isnan(v) else int(v)}" for _, visit, v in ranked)
            )
    outcomes["order"] = Outcome(
        not issues, "session_index follows the visit order", "; ".join(issues) or "as expected"
    )

    # ---- labels ------------------------------------------------------------
    issues = []
    n_checked = 0
    for i in raw:
        if not matcher.of_truth[i]:
            continue
        row = matcher.of_truth[i][0]
        for column, expected in truths[i].labels.items():
            n_checked += 1
            actual = matcher.value(row, column)
            if not _same(expected, actual):
                issues.append(f"{truths[i].key}.{column}: {expected} -> {_shown(actual)}")
    outcomes["labels"] = Outcome(
        not issues,
        f"{n_checked} labels",
        "; ".join(issues[:6]) + (f" (+{len(issues) - 6})" if len(issues) > 6 else "")
        if issues
        else "all as expected",
    )

    # ---- findings ----------------------------------------------------------
    kinds: set[str] = set() if run.findings is None else set(run.findings["kind"].astype(str))
    missing = sorted(variant.findings_present - kinds)
    wrong = sorted(variant.findings_absent & kinds)
    expected_text = ", ".join(sorted(variant.findings_present)) or "-"
    if variant.findings_absent:
        expected_text += "; not " + ", ".join(sorted(variant.findings_absent))
    outcomes["findings"] = Outcome(
        not missing and not wrong and run.findings is not None,
        expected_text,
        (f"missing {missing} " if missing else "")
        + (f"unexpected {wrong} " if wrong else "")
        + f"(reported: {', '.join(sorted(kinds)) or 'none'})",
    )

    # ---- reported ----------------------------------------------------------
    issues = []
    problem_rels = (
        [] if run.problems is None else [_rel(p, run.tree.root) for p in run.problems["path"]]
    )
    # Findings about *other* series (a duplicate, a protocol outlier against the
    # rest) do not report what is wrong with this one.
    incidental = {"duplicate_series", "protocol_outlier", "missing_sequence"}
    finding_rels = (
        []
        if run.findings is None
        else [
            _rel(path, run.tree.root)
            for path, kind in zip(run.findings["path"], run.findings["kind"], strict=True)
            if str(kind) not in incidental
        ]
    )
    for fault in run.tree.faults:
        rows_here = [row for row, rel in enumerate(matcher.rels) if _under(rel, fault.rel)]
        noted = any(
            str(matcher.value(row, "problems")) or str(matcher.value(row, "header_issues"))
            for row in rows_here
        )
        listed = any(_under(rel, fault.rel) for rel in problem_rels + finding_rels)
        if not (noted or listed):
            issues.append(f"{fault.rel} ({fault.what}) not reported")
        if rows_here and not fault.may_row:
            issues.append(f"{fault.rel} indexed as a series")
    outcomes["reported"] = Outcome(
        not issues,
        f"{len(run.tree.faults)} faults reported",
        "; ".join(issues) or "all reported",
    )

    # ---- select ------------------------------------------------------------
    issues = []
    for (criteria, expected_n), got in zip(variant.select, run.selected[1:], strict=False):
        if got != expected_n:
            issues.append(f"{json.dumps(dict(criteria))}: {expected_n} -> {got}")
    outcomes["select"] = Outcome(
        not issues,
        "; ".join(f"{json.dumps(dict(c))}={n}" for c, n in variant.select) or "-",
        "; ".join(issues) or "as expected",
    )

    # ---- summary -----------------------------------------------------------
    dates_text = json.dumps((run.summary or {}).get("dates", {}))
    outcomes["summary"] = Outcome(
        bool(variant.table_named) and variant.table_named in dates_text,
        f"dates point to {variant.table_named}",
        "named" if variant.table_named in dates_text else f"not named: {dates_text[:160]}",
    )
    return outcomes
