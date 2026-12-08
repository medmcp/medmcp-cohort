"""Tools: review a series selection per role, then confirm it for the roll-out."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, cast

from medmcp_cohort.tools.notice import SelectionState, announce, tell
from medmcp_cohort.tools.workspace import check_output_inside

if TYPE_CHECKING:
    import pandas as pd

_MAX_TABLE_ROWS = 20
_MAX_LISTED = 30
_MAX_REASON_CHARS = 220


class RankBy(TypedDict):
    """Rank candidates by a value from an external table (e.g. an MRIQC CSV).

    Attributes:
        table: Path of the CSV / TSV.
        column: The numeric column to rank by, e.g. ``"cnr"``.
        order: ``"max"`` (largest wins) or ``"min"``.
        join: How table rows match candidates: ``["subject", "session", "run"]``
            (columns subject_id / session_id / run_id, sub / ses / run ...) or
            ``["file"]`` (bids_name, file, filename, path); ``"run=run_id"``
            names a table column explicitly.
    """

    table: str
    column: str
    order: NotRequired[Literal["max", "min"]]
    join: NotRequired[list[str]]


class ReviewRowBrief(TypedDict):
    """One row that needs the person's decision.

    Attributes:
        subject_id: Subject.
        session_id: Session.
        collection: Collection, when the folder holds several (else empty).
        role: The role (canonical label).
        status: ``needs_decision`` or ``multiple_stations``.
        reason: Why the review did not pick one series.
        options: The candidate series, one line each: number, UID, description,
            then the facts to compare them by (slices, thickness, plane,
            coverage along the slice normal, overlap and time gap to the others,
            kernel, derived or original, study).
        suggestion: The series the quality preferences would take and why, or
            empty. Taken only by an override ``series: "suggested"``.
    """

    subject_id: str
    session_id: str
    collection: str
    role: str
    status: str
    reason: str
    options: list[str]
    suggestion: str


class ReviewQuestion(TypedDict):
    """A question the review could not decide: the user answers it before confirming.

    Attributes:
        question: The question, as written for the user.
        options: The answers to offer (series to pick, ``exclude``, or the call
            an answer leads to).
        sessions: ``"<subject> <session>"`` the question is about (truncated).
    """

    question: str
    options: list[str]
    sessions: list[str]


class ReviewSelectionResult(SelectionState):
    """Result of reviewing a selection per subject, session and role (a DRAFT).

    Attributes:
        draft: Always True: the review files are a draft, not a selection.
        summary: One sentence with the counts, to be repeated to the user.
        questions: What the user must answer before ``confirm_selection``: one
            per row to decide (with its options), one for sessions a selection
            filter left without a series, one for derived-only picks.
        next_step: That nothing is confirmed yet, and the call after the
            user's answer.
        review_csv_path: The DRAFT review table (one row per subject x session x
            role, with every candidate's facts).
        review_html_path: The same table as a page with the alternatives listed.
        review_record_path: JSON record of the review (rules, hashes, candidates)
            that ``confirm_selection`` reads.
        prefer: The ``prefer`` argument as applied; empty when none was given.
        rules_decided: True only when ``prefer`` / ``rank_by`` came with the
            user's words and so decided rows; False: they only ordered the
            suggestions and every alternative is still the user's decision.
        user_words: The user's words recorded for the rule (empty: none).
        preferences: Every preference ``prefer`` can name, with what it does, to
            turn a rule the user states ("the one with most images", "take
            run-01") into an argument; ``rank_by`` ranks by a table value.
        manifest_path: The ``select_series`` manifest that was reviewed.
        roles: The roles as the roll-out binds them (canonical labels).
        role_notes: How a written role was read, e.g. ``'T1' read as T1-contrast``.
        rule_version: Version of the rule set.
        rule_order: The rules in the order applied.
        n_subject_sessions: Subject-sessions in the manifest.
        counts: Review rows per status (ok, only_derived, needs_decision,
            multiple_stations, missing).
        counts_by_role: The same, per role.
        set_aside: Subject-sessions of the scope that get no rows: ``no cross-sectional
            imaging`` (radiographs only; not missing an MR or CT role) and
            ``repository copy`` (every image series also stored in another session,
            e.g. ``Ref/`` conversions next to ``In/`` DICOM; counted once there).
            Truncated.
        n_set_aside: How many per kind (``no_cross_sectional``, ``repository_copy``).
        needs_decision: The needs_decision and multiple_stations rows the person
            must decide (truncated).
        session_note: How the index groups series into sessions.
        review_table_markdown: The first rows of the table (rows to decide first).
        notice: Only when the stack rebuilt an out-of-date index or archived
            earlier results in this call: what to tell the user first.
        _render: Mandatory display instructions for this result.
    """

    draft: bool
    summary: str
    questions: list[ReviewQuestion]
    next_step: str
    _render: str
    review_csv_path: str
    review_html_path: str
    review_record_path: str
    manifest_path: str
    roles: list[str]
    role_notes: list[str]
    rule_version: str
    rule_order: list[str]
    prefer: list[str]
    rules_decided: bool
    user_words: str
    preferences: dict[str, str]
    n_subject_sessions: int
    counts: dict[str, int]
    counts_by_role: dict[str, dict[str, int]]
    set_aside: list[str]
    n_set_aside: dict[str, int]
    needs_decision: list[ReviewRowBrief]
    session_note: str
    review_table_markdown: str


def _short(text: str, limit: int = _MAX_REASON_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _unit_label(subject_id: str, session_id: str, collection: str = "") -> str:
    return " ".join(part for part in (subject_id, session_id) if part) + (
        f" ({collection})" if collection not in ("", ".") else ""
    )


def _review_questions(
    briefs: list[ReviewRowBrief],
    filtered: list[tuple[str, list[str]]],
    derived: list[str],
    again: str,
) -> list[ReviewQuestion]:
    """The concrete questions of a review: rows to decide, filtered-out sessions, reformats."""
    questions = [
        ReviewQuestion(
            question=(
                f"{_unit_label(item['subject_id'], item['session_id'], item['collection'])}, "
                f"{item['role']}: {item['reason']} Which series should be used?"
            ),
            options=[
                *item["options"],
                *(
                    [
                        "all parts together: keep every part as one set for this role "
                        "(override series 'all_parts')"
                    ]
                    if item["status"] == "multiple_stations"
                    else []
                ),
                *([f"the suggestion: {item['suggestion']}"] if item["suggestion"] else []),
                "exclude this subject-session",
            ],
            sessions=[_unit_label(item["subject_id"], item["session_id"], item["collection"])],
        )
        for item in briefs
    ]
    alternatives = [item for item in briefs if len(item["options"]) > 1]
    if len(alternatives) > 1:
        questions.append(
            ReviewQuestion(
                question=(
                    f"Or one rule for these {len(alternatives)} rows instead of a pick each? "
                    "E.g. 'the one with most images', 'the thinnest slices', 'take run-01', "
                    "'the highest CNR in the MRIQC table', or 'take the suggestions'."
                ),
                options=[
                    f"a rule the user states: {again.replace('<PREFER>', repr(['most_slices']))} "
                    "(or another name from `preferences`, or rank_by for a table value), with "
                    "user_words=<their words, verbatim>, then show the new review",
                    "take the suggestions: confirm_selection(..., take_suggestions=True)",
                    "decide each row",
                ],
                sessions=[
                    _unit_label(i["subject_id"], i["session_id"], i["collection"])
                    for i in alternatives[:_MAX_LISTED]
                ],
            )
        )
    if filtered:
        sessions = [unit for unit, _ in filtered]
        examples = "; ".join(f"{unit}: {names[0]}" for unit, names in filtered[:3])
        questions.append(
            ReviewQuestion(
                question=(
                    f"{len(filtered)} subject-session(s) are missing a role only because a "
                    f"selection filter removed the series that would fill it ({examples}). "
                    "Include them?"
                ),
                options=[
                    "include them: select_series again without that filter, then "
                    "review_selection again",
                    "leave them out of the roll-out",
                ],
                sessions=sessions[:_MAX_LISTED],
            )
        )
    if derived:
        questions.append(
            ReviewQuestion(
                question=(
                    f"{len(derived)} subject-session(s) have only a derived series "
                    "(reformat or processed copy) for a role; nothing original exists. Use "
                    "them?"
                ),
                options=["use the derived series", "exclude these subject-sessions"],
                sessions=derived[:_MAX_LISTED],
            )
        )
    return questions


def _read_record(path: Path) -> dict[str, Any]:
    import json

    try:
        loaded: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else {}


def _check_selection_index(folder: Path, stem: str, index_path: str, recorded_sha: str) -> str:
    """Make sure selection *stem* was made against the current index.

    A stale index is rebuilt (or archived) first. A selection made against an
    earlier version of the index is moved to the archive and refused with the
    ``select_series`` call that makes it again; it is never reviewed or
    confirmed as if it were current.

    Returns:
        A notice for the user when the index was rebuilt (the selection still
        matches it), else ``""``.

    Raises:
        StaleIndexError: The index is stale and too large to rebuild here.
        ValueError: The selection belongs to another version of the index.
    """
    import json

    from medmcp_cohort.engine.dataset_query import StaleIndexError
    from medmcp_cohort.engine.index_upkeep import (
        archive_files,
        refresh_if_stale,
        selection_family,
        sha256_path,
    )

    if not index_path or not Path(index_path).is_file():
        return ""
    index = Path(index_path).resolve()
    criteria = _read_record(folder / f"{stem}_criteria.json").get("criteria") or {}
    again = f"select_series(index_path='{index}', criteria={json.dumps(criteria)}, name='{stem}')"
    try:
        refresh = refresh_if_stale(index)
    except StaleIndexError as exc:
        raise StaleIndexError(
            f"{exc} The selection '{stem}' was made from that stale index and was archived "
            f"with it; after indexing, select again with {again}."
        ) from exc
    notice = "" if refresh is None else refresh.notice
    current = sha256_path(index)
    if not recorded_sha or current == recorded_sha:
        return notice
    archived = archive_files(
        folder,
        selection_family(folder, stem),
        label=f"stale-{stem}",
        reason="the selection was made against an earlier version of the index",
        current=f"select again with {again}",
    )
    from medmcp_cohort.engine.written import left_in_place_note

    where = ""
    if archived is not None and archived.folder is not None:
        where += f" Its files were moved to {archived.folder}."
    if archived is not None and archived.left:
        where += f" {left_in_place_note(archived.left)}"
    raise ValueError(
        f"{notice + ' ' if notice else ''}The selection '{stem}' was made against an earlier "
        f"version of the index {index}, so it is out of date and was not used.{where} Nothing "
        f"was reviewed or confirmed. Select again with {again}, then review the new manifest. "
        "Say so to the user; do not report the old selection, review or confirmation."
    )


def review_selection(
    manifest_path: Path,
    roles: list[str | list[str]],
    prefer: list[str] | None = None,
    output_dir: Path | None = None,
    check_same_visit: bool = True,
    rank_by: RankBy | None = None,
    user_words: str = "",
) -> ReviewSelectionResult:
    """Use this after select_series and before rolling a multi-input pipeline out.

    A pipeline that reads several series per session (a T1, a T1 with contrast,
    a FLAIR) needs exactly one series per input; a session often has two T1s
    (a repeat, a reformat, a second plane, a partial study). This writes a DRAFT
    table, one row per subject x session x role, that describes the candidates
    (slices, thickness, plane, coverage along the slice normal, 3D overlap and
    time gap between them, kernel, derived flag, study and series). It picks
    alone only where nothing is lost: localizers and masks out, a reformat or
    derived copy out when the original exists, the plane or CT kernel the
    request names, identical copies counted once. Every other row with several
    candidates is ``needs_decision`` with a suggestion and its reason; series
    covering different parts of the body (slabs, stations, in any orientation)
    are ``multiple_stations``; same-day studies of one subject kept as separate
    sessions are compared (``same_visit?``); a lone candidate whose study is
    labelled for another body region, or that covers much less than the role's
    candidates elsewhere, is asked about. Other statuses: ``ok``,
    ``only_derived`` (only a reformat or processed copy exists), ``missing``.
    Nothing is selected until ``confirm_selection``.

    ``prefer`` / ``rank_by`` without ``user_words`` only ORDER the suggestions:
    they never turn a row to decide into ``ok``. Rows are decided by the user,
    through ``confirm_selection`` with their reply (or ``take_suggestions``
    after they agreed), or by a rule they stated, passed with ``user_words``.

    Args:
        manifest_path: The ``selection_path`` of ``select_series``
            (``<name>_series.csv``).
        roles: The pipeline's inputs, e.g. ``["T1", "T1+contrast", "FLAIR"]``
            (``+contrast`` / ``-contrast`` after the sequence, ``@plane`` for one
            plane, e.g. ``"T2@sagittal"``). A bare ``T1`` next to
            ``T1+contrast`` means the unenhanced T1. A T1 role without a
            contrast state (``"T1"``) skips contrast-enhanced series when the
            session has another one; a session with only an enhanced one is
            ``needs_decision``. Other roles take any contrast state. Alternatives fill one
            role: ``"T2|STIR"``, ``"T2 or STIR"`` or ``["T2", "STIR"]`` picks
            one series per session among both sequences; the role is then
            called ``T2|STIR``.
        prefer: Only when the user stated a rule, with ``user_words``: the
            preferences that then decide among alternatives, in order, e.g.
            ``["most_slices"]`` for "the one with most images",
            ``["latest_series"]`` for "the last one", ``["run:1"]`` for "take
            run-01". Without ``user_words`` they only order the suggestions.
        rank_by: Only when the user asked to rank by a table value, with
            ``user_words``: e.g. ``{"table": ".../derivatives/mriqc/T1w.csv",
            "column": "cnr", "order": "max", "join": ["subject", "session",
            "run"]}`` for "the T1w with the highest CNR". No script needed.
        user_words: The user's words that asked for ``prefer`` / ``rank_by``,
            verbatim (e.g. "bei Wiederholungen jeweils run-01"). Never your own
            choice of a rule: leave it empty unless the user said it.
        output_dir: Optional; leave it out. Folder for the review files, by
            default next to the manifest.
        check_same_visit: Optional; leave it out. False only after the user
            said that same-day (or undated) studies of a subject are separate
            visits.

    Returns:
        A :class:`ReviewSelectionResult` (``confirmed: false``, ``draft: true``)
        with the counts, the rows to decide with their facts, ``questions`` and
        the ``confirm_selection`` call as ``next_step``.

    Raises:
        FileNotFoundError: If the manifest does not exist.
        ValueError: On an unknown sequence, plane or preference, or overlapping roles.
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in pandas, and importing it
    # eagerly would slow every startup handshake.
    import json

    from medmcp_cohort.engine.dataset_query import load_index, markdown_table
    from medmcp_cohort.engine.findings import series_findings
    from medmcp_cohort.engine.review import (
        PREFERENCES,
        RANK_BY_TEXT,
        SESSION_NOTE,
        UNRESOLVED,
        describe_series,
        run_review,
        selection_stem,
        series_name,
    )

    manifest = Path(manifest_path)
    stem = selection_stem(manifest)
    saved = _read_record(manifest.with_name(f"{stem}_criteria.json"))
    notice = _check_selection_index(
        manifest.parent,
        stem,
        str(saved.get("index_path") or ""),
        str(saved.get("index_sha256") or ""),
    )
    review, files, record = run_review(
        manifest,
        roles,
        prefer=list(prefer) if prefer else None,
        output_dir=output_dir,
        check_same_visit=check_same_visit,
        rank_by=dict(rank_by) if rank_by else None,
        user_words=user_words,
    )
    notice = " ".join(part for part in (notice, files.notice) if part)
    counts = review.counts()
    units = {row.unit for row in review.rows}
    pending = [row for row in review.rows if row.status in UNRESOLVED]
    briefs = [
        ReviewRowBrief(
            subject_id=row.unit[1],
            session_id=row.unit[2],
            collection=row.unit[0],
            role=row.role,
            status=row.status,
            reason=_short(row.reason, 600),
            options=[
                describe_series(c) + (f", uid {c['series_uid']}" if c["series_uid"] else "")
                for c in row.candidates
            ],
            suggestion=(
                f"{series_name(row.suggested)} ({_short(row.suggestion, 200)})"
                if row.suggested
                else ""
            ),
        )
        for row in pending[:_MAX_LISTED]
    ]
    table = files.frame.copy()
    table["chosen"] = [
        "" if not description and not number else f"#{number} {description}".strip()
        for number, description in zip(
            table["chosen_series_number"], table["chosen_description"], strict=True
        )
    ]
    table["suggested"] = [
        f"#{number}" if number else "" for number in table["suggested_series_number"]
    ]
    table["reason"] = table["reason"].map(_short)
    shown: pd.DataFrame = table[  # pyright: ignore[reportAssignmentType]
        [
            "subject_id",
            "session_id",
            "role",
            "status",
            "chosen",
            "suggested",
            "n_candidates",
            "reason",
        ]
    ]
    filtered = [
        (_unit_label(row.unit[1], row.unit[2], row.unit[0]), row.filtered_out)
        for row in review.rows
        if row.status == "missing" and row.filtered_out
    ]
    derived = [
        _unit_label(row.unit[1], row.unit[2], row.unit[0])
        for row in review.rows
        if row.status == "only_derived"
    ]
    again = (
        f"review_selection(manifest_path='{manifest.resolve()}', roles={json.dumps(roles)}, "
        "prefer=<PREFER>)"
    )
    questions = _review_questions(briefs, filtered, derived, again)
    user_rules = [*(["rank_by"] if review.rank_by else []), *review.prefer]
    decided_by_prefer = sum(
        1
        for row in review.rows
        if review.rules_decide and row.chosen and any(st["rule"] in user_rules for st in row.steps)
    )
    sentence = (
        f"DRAFT review (not confirmed) of {len(units)} subject-sessions x {len(review.roles)} "
        f"roles ({', '.join(r.label for r in review.roles)}): {counts['ok']} ok, "
        f"{counts['only_derived']} only derived (pickable, flagged), "
        f"{counts['needs_decision']} need a decision, "
        f"{counts['multiple_stations']} with several parts (slabs/stations), "
        f"{counts['missing']} missing."
    )
    if review.rules_decide:
        sentence += (
            f" {decided_by_prefer} row(s) decided by the user's rule {review.user_words!r} "
            f"({', '.join(user_rules)})."
        )
    elif user_rules:
        sentence += (
            f" {', '.join(user_rules)} was given without the user's words, so it only ordered "
            "the suggestions; it decided nothing."
        )
    aside = review.counts_set_aside()
    aside_parts = [
        f"{aside['no_cross_sectional']} without cross-sectional imaging (radiographs only, "
        "not counted as missing)"
        if aside["no_cross_sectional"]
        else "",
        f"{aside['repository_copy']} that only hold copies of series stored in other "
        "sessions (repository copies, counted once)"
        if aside["repository_copy"]
        else "",
    ]
    if any(aside_parts):
        sentence += " Set aside: " + "; ".join(p for p in aside_parts if p) + "."
    if filtered:
        sentence += (
            f" Of the missing, {len(filtered)} only lack the role because a selection filter "
            "removed the series that would fill it."
        )
    sentence += " Nothing is confirmed yet: the review is a draft until confirm_selection."
    review_csv = str(files.csv.resolve())
    confirm = (
        f"confirm_selection(review_path='{review_csv}', user_reply=<their reply, verbatim>, "
        "overrides=[...])"
    )
    next_step = (
        "NOT confirmed yet (the review is a DRAFT) — "
        + (
            f"ask the user the {len(questions)} question(s) in `questions` (each with its "
            "options) and wait for the answers. "
            if questions
            else "show the review and ask the user whether to confirm these picks. "
        )
        + f"After the user replied, in a later turn: {confirm} (override series: a series "
        "number, UID or path, 'suggested', 'all_parts' for a multiple_stations row, or "
        "'exclude'; take_suggestions=True when they said to take the suggestions). A reply "
        "that is a rule ('the one with most images', 'take run-01', 'highest CNR in "
        f"mriqc/T1w.csv') is first applied by {again} (or rank_by=...) with "
        "user_words=<their words, verbatim>, and the new review shown. Never pass prefer or "
        "rank_by you chose yourself to settle a question: without user_words they only order "
        "the suggestions. A reply that accepts ('ok', 'ja, passt so') means: call "
        "confirm_selection now with that reply. The selection is final only when "
        "confirm_selection returns confirmed_path; the review files are drafts."
    )
    aside_lines = [
        f"{item.unit[1]} {item.unit[2]}"
        + (f" ({item.unit[0]})" if item.unit[0] not in ("", ".") else "")
        + f": {_short(item.reason, 300)}"
        for item in review.set_aside[:_MAX_LISTED]
    ]
    notes = [role.note for role in review.roles if role.note]
    question_lines = "".join(
        f"- {item['question']} Options: "
        + " / ".join(f"({n}) {option}" for n, option in enumerate(item["options"], start=1))
        + "\n"
        for item in questions
    )
    result = ReviewSelectionResult(
        confirmed=False,
        draft=True,
        summary=sentence,
        questions=questions,
        next_step=next_step,
        review_csv_path=review_csv,
        review_html_path=str(files.html.resolve()),
        review_record_path=str(files.record.resolve()),
        manifest_path=str(Path(manifest_path).resolve()),
        roles=[role.label for role in review.roles],
        role_notes=notes,
        rule_version=str(record["rule_version"]),
        rule_order=review.rule_order,
        prefer=list(review.prefer),
        rules_decided=review.rules_decide,
        user_words=review.user_words,
        preferences={**PREFERENCES, "rank_by": RANK_BY_TEXT},
        n_subject_sessions=len(units),
        counts=counts,
        counts_by_role=review.counts_by_role(),
        set_aside=aside_lines,
        n_set_aside=aside,
        needs_decision=briefs,
        session_note=SESSION_NOTE,
        review_table_markdown=markdown_table(shown, _MAX_TABLE_ROWS),
        _render=(
            "DISPLAY RULES — follow exactly. DRAFT, NOT CONFIRMED: never say 'confirmed', "
            "'done' or 'selected' until confirm_selection has returned confirmed_path.\n"
            f"SAY THIS SENTENCE: {sentence}\n"
            + (
                "ASK THE USER, each with its options, then end your turn:\n" + question_lines
                if questions
                else ""
            )
            + f"NEXT STEP: {next_step}\n"
            "Do not open the CSV, use the shell or write a script.\n"
            + (f"Say how the roles were read: {' '.join(notes)}\n" if notes else "")
            + "Show review_table_markdown as it is (rows to decide first) and give "
            "review_html_path for the full table with every candidate's facts. Say "
            "session_note in one sentence.\n"
            "For each row in needs_decision, say why in one line and list its options with "
            "their facts (slices, thickness, coverage, overlap, time); give the suggestion as "
            "a suggestion, never as a decision. For multiple_stations offer: one part, all "
            "parts together (one set for the role), or exclude. A row marked same_visit? asks "
            "whether same-day studies are one visit (keep one session, exclude the other) or "
            "separate visits (keep both).\n"
            "Never claim a rule was applied unless rules_decided is true: a rule the user "
            "states is applied by calling review_selection again with prefer / rank_by and "
            "user_words=<their words>. Never answer a question yourself with prefer.\n"
            "If only_derived is not 0, say that those picks are reformats or processed "
            "copies (nothing original exists) and ask whether that is acceptable; exclude "
            "them by override if not.\n"
            + (
                "Name the set_aside sessions briefly: radiograph-only sessions are not "
                "missing the role, they hold no cross-sectional imaging; repository copies "
                "are the same series stored twice and are counted once under the original.\n"
                if review.set_aside
                else ""
            )
            + "A missing row may name a series 'not counted' with a pixel hint ('header: "
            "unknown; pixels suggest FLAIR (0.91), unverified'): say it as a hint, never as that "
            "sequence; after looking at the series the user may include it (select_series "
            "with unknown_policy {'sequence': 'include'}, then review again).\n"
            "Say that missing rows (no series for a role) leave that subject-session out of "
            "the roll-out unless the user picks a series for them. A missing row whose "
            "reason names a series 'removed by' a filter is not a session without that "
            "sequence: say which series and which filter, and ask.\n"
            "STOP HERE: end your turn after showing the table and asking. Do not call "
            f"confirm_selection in this turn. NEXT ACTION, after the user replies: {confirm}. "
            "NEVER start a roll-out from the select_series manifest or from this review, and "
            "never while a needs_decision or multiple_stations row is unresolved."
        ),
    )
    tell(result, series_findings(load_index(Path(manifest_path))))
    announce(result, notice)
    return result


class SelectionOverride(TypedDict):
    """The person's decision for one review row.

    Attributes:
        subject_id: Subject of the row.
        session_id: Session of the row; may be left out when the subject has one
            session (for ``exclude``: every session of the subject).
        role: The role, as in the review (``"T1+contrast"``).
        series: The series to use (series number, series UID or path of that
            session), ``"suggested"`` for the row's suggestion,
            ``"all_parts"`` to keep every part of a multiple_stations row as one
            set for the role, or ``"exclude"`` to leave the subject-session out.
        collection: Collection of the row, when the folder holds several.
    """

    subject_id: str
    session_id: NotRequired[str]
    role: str
    series: str
    collection: NotRequired[str]


class ConfirmSelectionResult(SelectionState):
    """The confirmed roll-out manifest and its provenance record.

    Attributes:
        summary: One sentence with the counts, to be repeated to the user.
        confirmed_path: Manifest for the roll-out: exactly one row per role per
            subject-session, in the ``select_series`` manifest layout plus the
            columns ``role``, ``decided_by`` and the index's own labels.
        provenance_path: JSON record: SHA-256 of this manifest, the source
            manifest and the index, the rule version and order, every automatic
            decision with its reason, every override with its time, the note and
            the counts. ``flow_diagram`` reads its exclusions.
        confirmed_sha256: SHA-256 of ``confirmed_path``.
        roles: The role labels to assign to the pipeline's inputs.
        n_subject_sessions_confirmed: Subject-sessions in the manifest.
        n_subject_sessions_excluded: Subject-sessions left out (missing role or
            excluded by override).
        n_series: Rows of the manifest.
        n_overrides: Overrides applied.
        excluded: The left-out subject-sessions with the reason (truncated).
        warnings: Confirmed series whose path also holds other series.
        notice: Only when the stack rebuilt an out-of-date index or archived
            earlier results in this call: what to tell the user first.
        _render: Mandatory display instructions for this result.
    """

    summary: str
    _render: str
    confirmed_path: str
    provenance_path: str
    confirmed_sha256: str
    roles: list[str]
    n_subject_sessions_confirmed: int
    n_subject_sessions_excluded: int
    n_series: int
    n_overrides: int
    excluded: list[dict[str, str]]
    warnings: list[str]


def confirm_selection(
    review_path: Path,
    user_reply: str,
    overrides: list[SelectionOverride] | None = None,
    note: str = "",
    take_suggestions: bool = False,
) -> ConfirmSelectionResult:
    """Use this only after the user has answered the review_selection table you showed them.

    Never call it in the same turn as review_selection: show the picks, the rows
    to decide and the only_derived / missing rows, then stop and wait. Call it in
    a later turn with the user's reply quoted verbatim in ``user_reply``; a note
    you write yourself ("User approved", "Automatic confirmation", a date or
    channel) is refused, and so is a call within seconds of the review.

    This writes the final selection: until it returns ``confirmed_path`` there
    is only the DRAFT review. When the user answers the review with an
    acceptance ("ok", "ja, passt so"), call this with that reply.

    Applies the user's overrides (pick another series, ``"suggested"``,
    ``"all_parts"`` to keep every part of a multiple_stations row as one set, or
    ``"exclude"`` a subject-session) to the review and writes the roll-out
    manifest: one series per role per subject-session (a kept set of parts: one
    row per part, numbered in ``part``). Refuses while any ``needs_decision`` or
    ``multiple_stations`` row has no override, and lists those rows. When the
    reply does not answer an open row (a needs_decision, multiple_stations or
    only_derived row: it neither accepts, nor names the row, its series or a
    rule for all rows), nothing is confirmed and those rows are returned as
    still open: ask the user about them. An ``exclude``, or one part of a
    multiple_stations row instead of all, must come from the reply (a sentence
    that leaves out that subject, session, series or side); otherwise it is
    refused and the row listed as still open. ``only_derived`` picks the reply
    accepts pass, flagged in the record. Subject-sessions with a
    missing role are left out and recorded with the reason. Every call starts
    from the review as written, so pass all overrides each time.

    Args:
        review_path: The ``review_csv_path`` of ``review_selection``
            (``<name>_review_DRAFT.csv``).
        user_reply: The user's own words in reply to the review, copied
            verbatim (e.g. ``"yes, but exclude P07"``); recorded in the
            provenance. Never paraphrase, summarise or invent it.
        overrides: The user's decisions, e.g. ``[{"subject_id": "P01",
            "session_id": "2020-01-03", "role": "T1", "series": "7"},
            {"subject_id": "P02", "role": "FLAIR", "series": "exclude"}]``.
        note: Optional; anything else worth recording (kept in the record).
            Not a substitute for user_reply.
        take_suggestions: Only when the user said to take the suggestions:
            every row to decide without an override takes its suggestion.

    Returns:
        A :class:`ConfirmSelectionResult` with the manifest, its SHA-256 and the
        provenance record.

    Raises:
        ValueError: If user_reply is not the user's reply, the review was
            written seconds ago (same turn), a row to decide is unresolved (the
            rows are listed),
            an override matches no row or series, or the review or manifest
            changed since the review.
    """
    from medmcp_cohort.engine.review import (
        check_review_age,
        check_user_reply,
        confirm_review,
        confirmed_role_labels,
        review_record,
        review_stem,
        selection_stem,
    )

    reviewed = review_record(Path(review_path))
    reply = check_user_reply(user_reply, reviewed)
    check_review_age(reviewed)
    folder, stem = review_stem(Path(review_path))
    index_info = cast("dict[str, Any]", reviewed.get("index") or {})
    manifest_info = cast("dict[str, Any]", reviewed.get("manifest") or {})
    manifest = Path(str(manifest_info.get("path") or folder / f"{stem}_series.csv"))
    notice = _check_selection_index(
        manifest.parent,
        selection_stem(manifest),
        str(index_info.get("path") or ""),
        str(index_info.get("sha256") or ""),
    )
    confirmation = confirm_review(
        Path(review_path),
        [dict(item) for item in overrides or []],
        note=note,
        user_reply=reply,
        take_suggestions=take_suggestions,
    )
    record = confirmation.record
    counts = record["counts"]
    roles = confirmed_role_labels(record)
    excluded = [
        {
            "subject_id": str(item["subject_id"]),
            "session_id": str(item["session_id"]),
            "reason": str(item["reason"]),
        }
        for item in record["excluded"][:_MAX_LISTED]
    ]
    sentence = (
        f"Confirmed {counts['subject_sessions_confirmed']} of "
        f"{counts['subject_sessions_reviewed']} subject-sessions "
        f"({counts['series_confirmed']} series, one per role: {', '.join(roles)}); "
        f"{counts['subject_sessions_excluded']} left out; "
        f"{counts['overrides_applied']} override(s) applied."
    )
    result = ConfirmSelectionResult(
        confirmed=True,
        summary=sentence,
        confirmed_path=str(confirmation.csv.resolve()),
        provenance_path=str(confirmation.record_path.resolve()),
        confirmed_sha256=str(record["confirmed_csv"]["sha256"]),
        roles=roles,
        n_subject_sessions_confirmed=int(counts["subject_sessions_confirmed"]),
        n_subject_sessions_excluded=int(counts["subject_sessions_excluded"]),
        n_series=int(counts["series_confirmed"]),
        n_overrides=int(counts["overrides_applied"]),
        excluded=excluded,
        warnings=list(record["warnings"])[:_MAX_LISTED],
        _render=(
            "DISPLAY RULES — follow exactly.\n"
            f"SAY THIS SENTENCE: {sentence}\n"
            "If warnings is not empty, repeat each warning before any roll-out.\n"
            "List the left-out subject-sessions (excluded) with their reason when there "
            "are any, and give provenance_path as the record of what was decided.\n"
            "NEXT ACTION: roll the pipeline out over confirmed_path (not the select_series "
            f"manifest), assigning each input one of these roles: {', '.join(roles)}. "
            'For the flow diagram, add {"kind": "confirmed", "path": <provenance_path>} '
            "after the selection."
        ),
    )
    announce(result, " ".join(part for part in (notice, confirmation.notice) if part))
    return result
