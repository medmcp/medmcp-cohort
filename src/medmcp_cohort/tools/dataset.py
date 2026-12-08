"""Tools: index an imaging dataset folder, describe it, and select series from it."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from medmcp_cohort.tools.notice import SelectionState, announce, tell
from medmcp_cohort.tools.workspace import check_output_inside

if TYPE_CHECKING:
    import pandas as pd

_MAX_TABLE_ROWS = 60
_MAX_FINDINGS_ROWS = 30
_MAX_WHAT_CHARS = 140
_MAX_PROTOCOL_NOTES = 12
#: Last line of the index and summary results: the assistant offers the check.
CHECK_OFFER = (
    "I can also check this dataset for inconsistencies (names vs. image headers, dates, "
    "protocol differences, missing scans) — want me to?"
)
_MAX_AVAILABILITY_ROWS = 40
_MAX_SUBJECTS = 60
_MAX_HINTS = 30

SequenceName = Literal[
    "T1",
    "T2",
    "FLAIR",
    "PD",
    "STIR",
    "DWI",
    "ADC",
    "SWI",
    "T2star",
    "DIXON",
    "perfusion",
    "bold",
    "fieldmap",
    "angio",
    "T1map",
    "MP2RAGE_INV1",
    "MP2RAGE_INV2",
    "localizer",
    "calibration",
    "segmentation",
    "CT",
    "XR",
    "PET",
    "other",
    "unknown",
]
PlaneName = Literal["axial", "coronal", "sagittal", "oblique", "mixed"]
UnknownField = Literal[
    "sequence", "contrast", "plane", "modality", "is_3d", "slice_thickness_mm", "session_index"
]


class IndexDatasetResult(SelectionState):
    """Compact summary of an indexed dataset (also stored as ``dataset_summary.json``).

    Attributes:
        schema_version: Version of the index layout.
        tool: Name of the tool that wrote the index.
        tool_version: Installed version of this stack.
        created: When the index was written (UTC, ISO 8601).
        dataset: Dataset name (BIDS ``Name`` or the folder name).
        dataset_dir: The indexed folder.
        index_path: Absolute path of ``series_index.csv`` (one row per series).
        summary_path: Absolute path of ``dataset_summary.json``.
        problems_path: CSV listing unreadable files, empty folders and the like,
            or None when there were none.
        newest_mtime: Newest modification time in the folder; a later change
            means the index is stale.
        n_files_seen: Files visited.
        n_subjects: Distinct subjects.
        n_sessions: Distinct subject-sessions: exams (a DICOM study, merged with
            its copies and fragments) or BIDS / folder sessions.
        n_series: Series (DICOM series or NIfTI images).
        sessions_per_subject: Minimum, median and maximum sessions per subject.
        n_subjects_with_2plus_sessions: Subjects with follow-up sessions.
        same_day_studies: DICOM studies sharing a patient and day: ``n_days``,
            ``n_separate_exams``, ``n_same_exam``, ``n_copies``, ``n_fragments``
            and a plain ``note`` ('' when no day holds two studies).
        input_kinds: Series per input kind (dicom, nifti, bids).
        modalities: Series per modality.
        sequences: Series per sequence label.
        planes: Series per plane (orientation).
        contrast: Series per contrast state (yes, no, unknown).
        date_coverage: "n sessions with a usable date / n sessions".
        n_sessions_with_date: Sessions with a usable date.
        first_session_date: Earliest session date, or None.
        last_session_date: Latest session date, or None.
        n_unknown_sequence: Series whose sequence could not be named.
        n_low_confidence_sequence: Series named with low confidence.
        n_unknown_plane: Series without a derivable plane.
        n_unknown_contrast: Series without evidence for or against contrast.
        n_localizer: Localizer and calibration series.
        n_derived: Derived series (reformats, vendor-processed images, maps).
        object_kinds: Series per kind: ``image``, ``mask`` (segmentations) and
            ``non_image`` (reports, dose records, screenshots).
        collections: Subjects, sessions and series per collection when subjects
            lie under several branches of the folder (empty otherwise).
        collections_note: Plain sentence about the collections, or empty.
        n_tables: Tabular files (CSV/TSV/XLSX) found in the folder.
        tables: The first of them: path, rows, columns, and which columns look
            like a subject id, a date, a time span or a visit label.
        tables_path: CSV listing all described tables, or None when there are none.
        n_archives: Archive files (.zip, .tar, .tar.gz ...) found; never opened.
        archives: Up to 8 of their paths.
        no_images_note: Why there are no (or not all) images: archives to extract,
            or only tables; empty otherwise.
        n_series_with_problems: Series carrying a note in their ``problems`` column.
        n_problems: Dataset-level problems recorded.
        problems: Dataset-level problems per kind.
        problem_examples: Up to three example paths per kind.
        description: One line saying what the folder holds (counts, modalities,
            sequences); the MedMCP core quotes it when a chat names the folder.
        pixel_hints_summary: With ``pixel_hints=True``: what the image model
            suggested (see ``pixel_second_opinion``); empty otherwise.
        notice: Only when the stack rebuilt an out-of-date index or archived
            earlier results in this call: what to tell the user first.
        _render: Mandatory display instructions for this result.
    """

    schema_version: int
    tool: str
    tool_version: str
    created: str
    dataset: str
    dataset_dir: str
    index_path: str
    summary_path: str
    problems_path: str | None
    newest_mtime: str
    n_files_seen: int
    n_subjects: int
    n_sessions: int
    n_series: int
    sessions_per_subject: dict[str, int | float]
    n_subjects_with_2plus_sessions: int
    same_day_studies: dict[str, int | str]
    input_kinds: dict[str, int]
    modalities: dict[str, int]
    sequences: dict[str, int]
    planes: dict[str, int]
    contrast: dict[str, int]
    date_coverage: str
    n_sessions_with_date: int
    first_session_date: str | None
    last_session_date: str | None
    n_unknown_sequence: int
    n_low_confidence_sequence: int
    n_unknown_plane: int
    n_unknown_contrast: int
    n_localizer: int
    n_derived: int
    object_kinds: dict[str, int]
    collections: dict[str, dict[str, int]]
    collections_note: str
    n_tables: int
    tables: list[dict[str, object]]
    tables_path: str | None
    n_archives: int
    archives: list[str]
    no_images_note: str
    n_series_with_problems: int
    n_problems: int
    problems: dict[str, int]
    problem_examples: dict[str, list[str]]
    description: str
    pixel_hints_summary: str
    _render: str


def _save_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write *frame* as CSV, record it as the stack's, and return the path."""
    from medmcp_cohort.engine.written import record_written

    frame.to_csv(path, index=False)
    record_written(path)
    return path


def _writable_dir(folder: Path, hint: str) -> Path:
    """Create *folder*, turning a write failure into an instruction to pass output_dir."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        # A fresh name: a fixed one could be a file of the user's, deleted here.
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".medmcp-write-test-"):
            pass
    except OSError as exc:
        raise PermissionError(f"cannot write into {folder} ({type(exc).__name__}). {hint}") from exc
    return folder


def _index_dir(root: Path, output_dir: Path | None, dirname: str) -> Path:
    """Where the index goes: never loose in a folder that contains the dataset.

    A model asked about ``<workspace>/cmb-mml/dicom`` passed the workspace as
    ``output_dir``, and the index and everything derived from it landed at the
    top of the workspace, beside every other dataset. A folder above the dataset
    gets the index in ``<folder>/.medmcp/<dataset path>/`` instead.
    """
    if output_dir is None:
        return root / dirname
    out = output_dir.resolve()
    if out != root and out in root.parents:
        return out / dirname / "_".join(root.relative_to(out).parts)
    return out


def _findings(index: Path | str | pd.DataFrame) -> list[str]:
    """The short findings for ``tell_the_user`` from an index file or its rows."""
    import pandas as pd

    from medmcp_cohort.engine.dataset_query import load_index
    from medmcp_cohort.engine.findings import series_findings

    return series_findings(index if isinstance(index, pd.DataFrame) else load_index(index))


def _fresh_index(index_path: Path | str) -> tuple[Path, str]:
    """Resolve an index and rebuild it first when it is stale and small enough.

    Returns:
        The index CSV and a notice for the user ("" when it was current).

    Raises:
        StaleIndexError: When it is stale and too large to rebuild in this call;
            its old files were moved to an archive folder first.
    """
    from medmcp_cohort.engine.dataset_query import resolve_index_path
    from medmcp_cohort.engine.index_upkeep import refresh_if_stale

    source = resolve_index_path(index_path)
    refresh = refresh_if_stale(source.resolve())
    return source, "" if refresh is None else refresh.notice


def index_dataset(
    dataset_dir: Path, output_dir: Path | None = None, pixel_hints: bool = False
) -> IndexDatasetResult:
    """Use this when asked what is in a folder of scans: subjects, sessions, sequences, dates.

    Call it once, first, for ANY question about the contents of an imaging folder:
    what is in this folder, how many subjects / patients / sessions / timepoints /
    visits, which sequences (T1, T2, FLAIR, DWI, CT ...) exist, with or without
    contrast, in which orientation (axial, coronal, sagittal), on which dates,
    which scans are missing, or before you select / filter / pick "only the
    coronal ones". Never list folders or read headers by shell or script for
    these questions.

    Walks a folder holding DICOM, NIfTI (with or without JSON sidecars), BIDS,
    MetaImage (.mha/.mhd) or NRRD, or a mix, reads headers only (no pixel data),
    and writes ``series_index.csv``:
    one row per series with subject, session, session date, sequence, contrast,
    plane, voxel size, scanner, age and sex. If the folder holds several
    collections (e.g. ``cross_sectional/`` and ``longitudinal/``) the counts are
    also given per collection. Clinical tables (CSV/TSV/XLSX) found in the folder
    are listed with their columns, not analysed. Every derived label has an evidence
    column; what cannot be derived is ``unknown``, never guessed. Unreadable
    files are recorded, not fatal. Masks, label maps and registered images other
    MedMCP tools wrote beside the scans (``<stem>…_desc-<method>…``, set folders
    ``<stem>_desc-<method>/``) are not series and are only counted. The index
    stays in the dataset's own ``.medmcp/`` (MedMCP's file convention), not in
    ``results/medmcp/``.

    Args:
        dataset_dir: Absolute path of the dataset folder.
        output_dir: Folder for the index. Leave it out: the default,
            ``<dataset_dir>/.medmcp/``, is where every other tool looks. Pass a
            workspace folder only when the dataset is read-only. A folder that
            contains the dataset (such as the workspace itself) gets the index in
            its own ``.medmcp/<dataset path>/`` instead of loose files at its top.
            Writing outside the workspace is not permitted.
        pixel_hints: Optional; leave it out (off). True also runs
            ``pixel_second_opinion`` on the new index: an image model suggests
            T1/T2/FLAIR for brain MR series whose sequence is unknown and a body
            region where headers name none (CPU, about half a second per such
            series). Use it only when the user asks for it.

    Returns:
        An :class:`IndexDatasetResult`: counts plus the path of the index. The
        table itself is the CSV, not the returned JSON.

    Raises:
        NotADirectoryError: If ``dataset_dir`` is not a folder.
        PermissionError: If the index cannot be written; pass ``output_dir``.
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in pandas, pydicom and
    # nibabel, and importing them eagerly would slow every startup handshake.
    from medmcp_cohort.engine.dataset_index import INDEX_DIRNAME
    from medmcp_cohort.engine.index_upkeep import write_index

    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"dataset folder not found: {root}")
    out_dir = _writable_dir(
        _index_dir(root, Path(output_dir) if output_dir is not None else None, INDEX_DIRNAME),
        "Pass output_dir=<a writable workspace folder> to index_dataset.",
    )
    written = write_index(root, out_dir)
    summary = written.summary
    index_path = written.index_path
    archive_note = written.archive_note()

    if summary["n_series"] == 0:
        render = (
            "DISPLAY RULES — follow exactly:\n"
            f"SAY THIS: {summary['no_images_note']} Ask for the right folder (or for the "
            "archives to be extracted); do not search or extract by shell.\n"
        )
    else:
        collections = (
            f"COLLECTIONS — say this first: {summary['collections_note']} Give the counts "
            "per collection from 'collections'. If the question names one of them (e.g. "
            "'the cross sectional dataset'), answer with that collection's counts, not "
            "the totals.\n"
            if summary["collections"]
            else ""
        )
        render = (
            "DISPLAY RULES — follow exactly:\n" + collections + "Answer from these numbers "
            "only: n_subjects, n_sessions (timepoints), n_series, the sequences and planes "
            "counts, contrast counts and date_coverage. Say 'unknown' for unknown values "
            "(n_unknown_sequence, n_unknown_plane, n_unknown_contrast) and mention "
            "n_low_confidence_sequence and any problems; never fill gaps yourself.\n"
            + "Do NOT list folders, read headers or write a script: the table is "
            "index_path.\n"
            "'tables' lists clinical tables found in the folder; dates, intervals and "
            "scores may be in them (medmcp-stats describe_table reads them). To merge "
            "or combine them, pivot, compute a column or count per subject, use "
            "transform_table, not a script.\n"
            "NEXT ACTION: for sessions per subject, dates, time between sessions, an "
            "availability table or missing scans call summarize_dataset(index_path) once; "
            "to pick series (only coronal, only FLAIR, T1 with contrast and FLAIR in one "
            "session) call select_series(index_path, criteria).\n"
            f"END your answer with this line (once per dataset): {CHECK_OFFER} If the user "
            "agrees, call check_dataset(index_path)."
        )
    unsure = int(summary.get("n_unknown_sequence", 0) or 0) + int(
        summary.get("n_low_confidence_sequence", 0) or 0
    )
    summary["pixel_hints_summary"] = ""
    if pixel_hints and summary["n_series"]:
        opinion = pixel_second_opinion(index_path)
        summary["pixel_hints_summary"] = opinion["summary"]
        render += (
            f"PIXEL HINTS — say this too: {opinion['summary']} Present them only as hints "
            "next to the header value, never as the sequence.\n"
        )
    elif unsure and summary["n_series"]:
        render += (
            f"OFFER (one line): {unsure} series have an unknown or unsure sequence; "
            "pixel_second_opinion can ask an image model for a T1/T2/FLAIR hint on brain "
            "MR (unverified, CPU, about half a second per series).\n"
        )
    result = IndexDatasetResult(**summary, confirmed=False, _render=render)  # type: ignore[typeddict-item]
    tell(result, _findings(index_path) if summary["n_series"] else [])
    if archive_note:
        announce(result, archive_note)
    return result


class SummarizeDatasetResult(SelectionState):
    """Dataset description derived from the series index.

    Every key is always present; a value that does not apply is None.

    Attributes:
        index_path: The index the summary was computed from.
        collection: The collection the figures are restricted to, or None.
        collections: Subjects, sessions and series per collection when the folder
            holds several (empty for a single-branch folder).
        collections_note: What the figures cover when there are collections.
        n_subjects: Distinct subjects.
        n_sessions: Distinct subject-sessions: exams (a DICOM study, merged with
            its copies and fragments) or BIDS / folder sessions.
        n_visits: Distinct subject-visits: DICOM exams of one day count once.
        same_day_studies: DICOM studies sharing a patient and day, as in the
            index summary, with a plain ``note``.
        n_series: Series in the index.
        sessions_per_subject: How many subjects have 1, 2, 3 ... sessions.
        n_subjects_with_2plus_sessions: Subjects with at least two sessions.
        dates: Date coverage, to be reported with every interval: sessions in
            total and with a date, subjects with at least one interval, a note
            naming the sessions left out for lack of a date, and the tables in
            the folder that may hold dates.
        intervals_available: False when no interval between sessions can be computed.
        interval_note: What the intervals mean, or why there are none and where
            dates could come from.
        interval_days_first_to_second: n, mean, median, min, max of the days
            between each subject's first and second session (pandas ``describe``).
        interval_days_all_consecutive: The same over all pairs of consecutive sessions.
        interval_days_by_session_pair: The same per pair ("session 1 -> 2").
        interval_days_excluding_zero: All consecutive pairs except those 0 days
            apart (same-day studies, repeat scans within one label week).
        n_zero_intervals: Consecutive pairs 0 days apart.
        followup_days_first_to_last: Per subject with 2+ timed sessions, days
            from the first to the last session.
        interval_basis: Intervals per basis: ``date`` (calendar dates) or
            ``label_weeks`` / ``label_days`` / ``label_months`` / ``label_years``
            (derived from session labels such as ``week-012``, not from dates).
        interval_label_unit: ``week``, ``day``, ``month`` or ``year`` when every
            interval comes from labels of that unit, else None.
        interval_in_label_unit_all_consecutive: interval_days_all_consecutive in
            that unit (e.g. weeks), or None.
        interval_in_label_unit_excluding_zero: interval_days_excluding_zero in
            that unit, or None.
        followup_in_label_unit: followup_days_first_to_last in that unit, or None.
        intervals_table_markdown: The per-subject interval table, ready to show.
        availability_table_markdown: Subject x session x sequence, ready to show.
        sequences: Series per sequence (``+contrast`` marks enhanced series).
        planes: Series per plane.
        modalities: Series per modality.
        scanners: Series per scanner (manufacturer, model, field strength).
        n_unknown_sequence: Series with unknown sequence.
        n_low_confidence_sequence: Series whose sequence label is low-confidence.
        n_unknown_plane: Series with unknown plane.
        n_unknown_contrast: Series with unknown contrast.
        n_series_not_in_a_session: Series that could not be assigned to a session.
        sessions_path: CSV with one row per subject-session (date, index, series).
        availability_path: CSV subject x session x sequence (series counts).
        intervals_path: CSV with one row per pair of consecutive sessions.
        sessions_without_date_path: CSV listing the sessions without a date.
        required: The parsed ``require`` list.
        n_sessions_with_all_required: Sessions holding every required sequence.
        n_sessions_missing_required: Sessions lacking at least one.
        n_subjects_with_all_required_in_one_session: Subjects with a complete session.
        n_subjects_without_a_complete_session: Subjects without one.
        sessions_with_each_required: Sessions holding each required sequence.
        requirement_note: How contrast is counted.
        missing_path: CSV listing each session and what it lacks.
        group_by: The field counted by (``study_description`` or ``session_id``),
            or None.
        groups: Per value of that field: ``n_subjects``, ``n_sessions`` and
            ``n_series`` (every series, masks included), or None.
        group_combinations: Subjects per combination of values they have, e.g.
            ``{"Intraop + Preop": 114}``: "how many have both a pre-op and an
            intra-op study". None without ``group_by``.
        groups_table_markdown: ``groups`` as a table, ready to show ("" without
            ``group_by``).
        groups_path: CSV of ``groups``, or None.
        n_pixel_hints: Series with a hint from ``pixel_second_opinion`` (0 if it
            was not run).
        pixel_hints: Those hints, one line each: the header value first, then what
            the pixels suggest, "unverified" (truncated).
        notice: Only when the stack rebuilt an out-of-date index or archived
            earlier results in this call: what to tell the user first.
        _render: Mandatory display instructions for this result.
    """

    index_path: str
    collection: str | None
    collections: dict[str, dict[str, int]]
    collections_note: str
    n_subjects: int
    n_sessions: int
    n_visits: int
    same_day_studies: dict[str, int | str]
    n_series: int
    sessions_per_subject: dict[str, int]
    n_subjects_with_2plus_sessions: int
    dates: dict[str, int | str | list[str]]
    intervals_available: bool
    interval_note: str
    interval_days_first_to_second: dict[str, int | float] | None
    interval_days_all_consecutive: dict[str, int | float] | None
    interval_days_by_session_pair: dict[str, dict[str, int | float]] | None
    interval_days_excluding_zero: dict[str, int | float] | None
    n_zero_intervals: int | None
    followup_days_first_to_last: dict[str, int | float] | None
    interval_basis: dict[str, int]
    interval_label_unit: str | None
    interval_in_label_unit_all_consecutive: dict[str, int | float] | None
    interval_in_label_unit_excluding_zero: dict[str, int | float] | None
    followup_in_label_unit: dict[str, int | float] | None
    intervals_table_markdown: str
    availability_table_markdown: str
    sequences: dict[str, int]
    planes: dict[str, int]
    modalities: dict[str, int]
    scanners: dict[str, int]
    n_unknown_sequence: int
    n_low_confidence_sequence: int
    n_unknown_plane: int
    n_unknown_contrast: int
    n_series_not_in_a_session: int
    sessions_path: str
    availability_path: str
    intervals_path: str
    sessions_without_date_path: str
    required: list[str] | None
    n_sessions_with_all_required: int | None
    n_sessions_missing_required: int | None
    n_subjects_with_all_required_in_one_session: int | None
    n_subjects_without_a_complete_session: int | None
    sessions_with_each_required: dict[str, int] | None
    requirement_note: str | None
    missing_path: str | None
    group_by: str | None
    groups: list[dict[str, str | int]] | None
    group_combinations: dict[str, int] | None
    groups_table_markdown: str
    groups_path: str | None
    n_pixel_hints: int
    pixel_hints: list[str]
    _render: str


def summarize_dataset(
    index_path: Path,
    require: list[str | list[str]] | None = None,
    collection: str | None = None,
    output_dir: Path | None = None,
    group_by: Literal["study_description", "session_id"] | None = None,
) -> SummarizeDatasetResult:
    """Use this when asked how many sessions, how far apart they are, or which scans are missing.

    Answers, from the series index only: how many subjects and sessions
    (timepoints, visits) and on which dates; the time between sessions / how far
    apart session 1 and 2 are / average duration between timepoints / follow-up
    interval, per subject (as a ready table) and on average; which sequences
    each subject and session has (availability table, contrast marked); how many
    axial, coronal and sagittal series; which scanners and modalities; and which
    subjects or sessions are missing a required scan. Statistics (n, mean,
    median, min, max) come from pandas, never from you.

    Only ``index_path`` is needed; call it once. Sessions without a date are
    left out of the intervals and named in ``dates``. If the images carry no
    dates at all it says so, never invents an interval, and names the clinical
    tables in the folder that may hold the dates.

    Args:
        index_path: The dataset folder that was indexed (its ``.medmcp/`` index
            is used), or the ``series_index.csv`` written by ``index_dataset``.
        require: Optional. Sequences every session should have, e.g.
            ``["FLAIR", "T1+contrast"]``. Append ``+contrast`` for
            contrast-enhanced, ``-contrast`` for explicitly unenhanced. An inner
            list is a set of alternatives: ``[["T2", "STIR"], "T1"]`` means
            T2 or STIR, and T1.
        collection: Optional. Restrict to one collection when the folder holds
            several (names are in the ``collections`` of the index summary),
            e.g. ``"cross_sectional/raw"`` or just ``"cross_sectional"``.
        output_dir: Optional; leave it out. Folder for the tables, by default
            next to the index (``<dataset_dir>/.medmcp/``). Writing outside it is
            not permitted.
        group_by: Optional. ``"study_description"`` counts subjects, sessions
            and series per study (visit) description, e.g. ``Preop`` /
            ``Intraop``, and subjects per combination (``group_combinations``):
            use it for "how many patients have both a pre-op and an intra-op
            study". ``"session_id"`` does the same per session label (BIDS
            ``ses-preop``, which has no study description).

    Returns:
        A :class:`SummarizeDatasetResult`: figures, the interval and availability
        tables as markdown, and the paths of the full CSV tables.

    Raises:
        FileNotFoundError: If there is no index yet; run ``index_dataset`` first.
        ValueError: If ``require`` names an unknown sequence, ``collection``
            does not exist or ``group_by`` is not a valid field (valid names
            are listed).
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in pandas, and importing it
    # eagerly would slow every startup handshake.
    from medmcp_cohort.engine.dataset_query import (
        filter_collection,
        load_index,
        load_tables,
        markdown_table,
        summarize_index,
    )

    source, notice = _fresh_index(index_path)
    index_frame = load_index(source)
    summary = summarize_index(
        index_frame,
        require or [],
        tables=load_tables(source),
        collection=collection,
        group_by=group_by,
    )
    out_dir = _writable_dir(
        Path(output_dir) if output_dir is not None else source.parent,
        "Pass output_dir=<a writable workspace folder> to summarize_dataset.",
    )
    facts = dict(summary.facts)
    facts["index_path"] = str(source.resolve())
    facts["sessions_path"] = str(_save_csv(summary.sessions, out_dir / "sessions.csv").resolve())
    facts["availability_path"] = str(
        _save_csv(summary.availability, out_dir / "availability.csv").resolve()
    )
    facts["intervals_path"] = str(
        _save_csv(summary.intervals, out_dir / "session_intervals.csv").resolve()
    )
    facts["sessions_without_date_path"] = str(
        _save_csv(summary.undated, out_dir / "sessions_without_date.csv").resolve()
    )
    interval_columns = [
        "subject_id",
        "from_session",
        "to_session",
        "from_date",
        "to_date",
        "interval_days",
    ]
    if set(facts["interval_basis"]) - {"date"}:
        interval_columns.append("interval_basis")
    facts["intervals_table_markdown"] = (
        markdown_table(cast("pd.DataFrame", summary.intervals[interval_columns]), _MAX_TABLE_ROWS)
        if len(summary.intervals)
        else ""
    )
    facts["availability_table_markdown"] = markdown_table(
        summary.availability.drop(columns="session_index"), _MAX_AVAILABILITY_ROWS
    )
    facts["missing_path"] = (
        str(_save_csv(summary.missing, out_dir / "missing_required.csv").resolve())
        if require
        else None
    )
    facts["groups_path"] = (
        str(_save_csv(summary.groups, out_dir / f"groups_by_{group_by}.csv").resolve())
        if group_by
        else None
    )
    facts["groups_table_markdown"] = (
        markdown_table(summary.groups, _MAX_TABLE_ROWS) if group_by else ""
    )
    hint_lines = _hint_lines(source, filter_collection(index_frame, collection))
    facts["n_pixel_hints"] = len(hint_lines)
    facts["pixel_hints"] = hint_lines[:_MAX_HINTS]
    dates_note = str(facts["dates"]["note"])
    facts["_render"] = (
        "DISPLAY RULES — follow exactly. This one result is complete: do NOT call "
        "summarize_dataset again, and do NOT open the CSV files, use the shell or write a "
        "script to reformat them.\n"
        + (
            f"COLLECTIONS — say this first: {facts['collections_note']}\n"
            if facts["collections_note"]
            else ""
        )
        + (
            "ANSWER PER COLLECTION, never with the totals alone: "
            + "; ".join(
                f"{name}: {counts['n_subjects']} subjects, {counts['n_sessions']} sessions"
                for name, counts in facts["collections"].items()
            )
            + ". If the question names one collection (e.g. 'the cross-sectional dataset'), "
            "answer with that collection's line only.\n"
            if facts["collections"] and not facts["collection"]
            else ""
        )
        + f"DATES — say this with any statement about dates or intervals: {dates_note}\n"
        + (
            "Give n_visits (the days) with n_sessions.\n"
            if facts["same_day_studies"]["note"]
            else ""
        )
        + "Report n_subjects, n_sessions and sessions_per_subject. Quote statistics exactly "
        "as returned, in days: interval_days_first_to_second (first to second session) "
        "and interval_days_all_consecutive (all pairs of consecutive sessions); name which "
        "one you quote. Do NOT compute, average or convert anything yourself.\n"
        + (
            "LABEL-DERIVED INTERVALS — interval_basis shows intervals derived from session "
            "labels (such as week-012), not from dates: say so with every such interval, "
            "e.g. 'derived from the week labels, not from scan dates'. When "
            "interval_label_unit is set, quote interval_in_label_unit_all_consecutive "
            "(and interval_in_label_unit_excluding_zero, followup_in_label_unit) in that "
            "unit as returned.\n"
            if set(facts["interval_basis"]) - {"date"}
            else ""
        )
        + "If a table is asked for, paste intervals_table_markdown (or "
        "availability_table_markdown) exactly as it is and give the CSV path "
        "(intervals_path / availability_path) for the rest.\n"
        "If intervals_available is false, say that the time between sessions cannot be "
        "determined from the image metadata and repeat the DATES sentence, including the "
        "tables it names; never estimate an interval and do not stop without naming them.\n"
        "Report unknown counts as unknown (n_unknown_sequence, n_unknown_plane, "
        "n_unknown_contrast) and mention n_low_confidence_sequence. If 'required' is not "
        "null, report n_subjects_with_all_required_in_one_session and "
        "n_sessions_missing_required and repeat requirement_note.\n"
        + (
            f"GROUPS — counts per {group_by}: paste groups_table_markdown as it is and report "
            "group_combinations (subjects per combination of values, e.g. 'Intraop + Preop' "
            "= subjects with both).\n"
            if group_by
            else ""
        )
        + (
            "PIXEL HINTS — list pixel_hints as they are (header value first, then what the "
            "image model suggests, 'unverified'). They are not labels: the counts above "
            "and select_series use the header labels only.\n"
            if hint_lines
            else ""
        )
        + "NEXT ACTION: to pick series or subjects by sequence, contrast, plane, "
        "session, series description or study description call select_series(index_path, "
        "criteria); to require one series per visit type (e.g. a tumour segmentation in "
        "the pre-op study AND a residual segmentation in the intra-op study) use its "
        "require_in_visits.\n"
        f"END your answer with this line unless you already offered it for this dataset: "
        f"{CHECK_OFFER} If the user agrees, call check_dataset(index_path)."
    )
    result = SummarizeDatasetResult(**facts, confirmed=False)  # type: ignore[typeddict-item]
    tell(result, _findings(filter_collection(index_frame, collection)))
    announce(result, notice)
    return result


class VisitRequirement(TypedDict, total=False):
    """One item of ``require_in_visits``: what ONE series of the subject must match.

    Give at least one key; all given keys must hold for the same series.
    Texts are case-insensitive substrings, or a regular expression after
    ``re:``; a list means any of them.

    Attributes:
        description: Series description text, e.g. ``["tumor seg"]``.
        study_description: Visit text: the study description (``Preop``), or
            the session label where there is none (``ses-preop``).
        sequence: A sequence in the ``require_in_session`` notation, e.g.
            ``"T1+contrast"``; a list holds alternatives.
        modality: DICOM modalities, e.g. ``["MR"]`` or ``["SEG"]``.
    """

    description: list[str]
    study_description: list[str]
    sequence: str | list[str]
    modality: list[str]


class SeriesCriteria(TypedDict, total=False):
    """Conditions for ``select_series``; all given conditions must hold.

    Attributes:
        sequence: Keep series with one of these sequences, e.g. ``["FLAIR"]``.
        contrast: ``"yes"`` for contrast-enhanced, ``"no"`` for explicitly
            unenhanced series.
        plane: Keep series in one of these planes (orientation), e.g.
            ``["coronal"]``. ``oblique`` is more than 30 degrees off every axis;
            ``mixed`` is a series holding several planes (multi-plane localizer).
        modality: Keep these DICOM modalities, e.g. ``["MR"]`` or ``["CT"]``.
        description: Keep series whose SeriesDescription contains one of these
            texts (case-insensitive), e.g. ``["tumor seg"]``; a text starting
            with ``re:`` is a regular expression (``"re:^3D_AX_T1"``).
        study_description: Keep series whose visit is described by one of these
            texts: the study description (``Preop``, ``Intraop``), or the session
            label where there is none (``ses-preop``). Same matching as
            ``description``.
        is_3d: True for 3D acquisitions, False for 2D.
        min_slice_thickness_mm: Smallest slice thickness to keep.
        max_slice_thickness_mm: Largest slice thickness to keep.
        session_index: Keep these sessions per subject: numbers (1 is the first
            session) or ``"first"`` / ``"last"``, the subject's own first and
            last session, e.g. ``["first", "last"]`` for "first and last
            session per subject". Sessions are ordered by date when every
            session of the subject has one, else by session label; the result
            says which (``session_order``). The manifest, and the confirmed
            list after review, then has ``session_position`` (``first``,
            ``last``, or ``first+last`` for a subject's only session).
        subjects: Keep only these subject ids.
        collection: Keep only this collection, when the folder holds several.
        run: Keep BIDS images with these ``run-`` labels, e.g. ``["01"]``
            ("take run-01"); leading zeros are ignored.
        acq: Keep BIDS images with these ``acq-`` labels, e.g. ``["mp2rage"]``.
        min_b_value: Keep diffusion series holding a b-value of at least this
            (s/mm²), e.g. ``800`` for high-b DWI: a series with b0 and b1400
            images in one series is kept (see ``b_values`` in the index).
        require_in_session: Keep only series from sessions that hold ALL of
            these, e.g. ``["T1+contrast", "FLAIR"]`` (``+contrast`` /
            ``-contrast`` after the sequence). An inner list holds alternatives,
            any one of which is enough: ``[["T2", "STIR"], "T1"]`` keeps
            sessions with a T1 and a T2 or a STIR.
        require_in_visits: Keep only subjects that, for EVERY item, have one
            series matching it; each item may be met in a different visit, e.g.
            ``[{"study_description": "preop", "description": "tumor seg"},
            {"study_description": "intraop", "description": "tumor_residual
            seg"}]``. Judged on every series of the subject, masks included; the
            result counts subjects per item and for all items together.
        include_localizers: Keep localizers, scouts and topograms (excluded by
            default).
        include_masks: Keep segmentation masks and non-image objects such as
            reports, dose records and screenshots (excluded by default).
        exclude_derived: Drop derived image series such as reformats (MPR) and
            vendor-processed images. They are kept by default, because a
            reformatted coronal series is what clinicians call "the coronal".
        unknown_policy: Per field, ``"exclude"`` (default) or ``"include"`` series
            whose value is unknown, e.g. ``{"contrast": "include"}``.
    """

    sequence: list[SequenceName]
    contrast: Literal["yes", "no"]
    plane: list[PlaneName]
    modality: list[str]
    description: list[str]
    study_description: list[str]
    is_3d: bool
    min_slice_thickness_mm: float
    max_slice_thickness_mm: float
    session_index: list[int | Literal["first", "last"]]
    subjects: list[str]
    collection: str
    run: list[str]
    acq: list[str]
    min_b_value: float
    require_in_session: list[str | list[str]]
    require_in_visits: list[VisitRequirement]
    include_localizers: bool
    include_masks: bool
    exclude_derived: bool
    unknown_policy: dict[UnknownField, Literal["exclude", "include"]]


class SelectionQuestion(TypedDict):
    """A decision the selection could not make on its own: the user answers it.

    Attributes:
        filter: The criterion that caused it (``description``, ``exclude_derived``,
            ``plane`` ...).
        question: The question to put to the user, as written.
        options: The answers, each with the call it leads to.
        n_sessions: Sessions concerned.
        sessions: ``"<subject> <session>"`` of those sessions (truncated).
        examples: The series concerned (truncated).
    """

    filter: str
    question: str
    options: list[str]
    n_sessions: int
    sessions: list[str]
    examples: list[str]


class SelectSeriesResult(SelectionState):
    """Result of selecting series from the index.

    Attributes:
        summary: One sentence with the counts, to be repeated to the user.
        questions: Sessions a single filter alone left without any match (e.g. an
            angiogram whose description lacks the 'tof' asked for, or only a
            reformat under ``exclude_derived``): one question per filter, to ask
            the user before reviewing. Empty when there is nothing to ask.
        next_step: The call to make next (``review_selection``) and that nothing
            is confirmed yet.
        selection_path: CSV manifest of the selected series (index rows, with paths).
        criteria_path: JSON file with the criteria as applied and the flow, for
            reproducibility and ``flow_diagram``.
        index_path: The index the selection was made from.
        n_selected_series: Selected series.
        n_selected_sessions: Sessions with at least one selected series.
        n_selected_sessions_repository_copies: Of these, sessions whose every image
            series is also stored in another session (a repository copy, such as
            converted ``Ref/`` NIfTI next to ``In/`` DICOM).
        n_selected_subjects: Subjects with at least one selected series.
        n_selected_derived: Selected series that are derived images (reformats,
            vendor-processed); ``is_derived`` in the manifest marks them.
        n_localizers_held_back: Localizers that match the criteria but are
            excluded by default.
        n_masks_held_back: Masks and non-image objects that match the criteria
            but are excluded by default.
        flow: One entry per criterion: series/sessions/subjects left, the ids of
            the subjects it removed (``subjects_removed_ids``), how many it
            removed and how many of those were dropped as unknown.
        dropped_as_unknown: Series dropped because a value was unknown, per field.
        n_sessions_if_unknown_contrast_counted: Sessions that would satisfy
            ``require_in_session`` if unknown contrast counted, or None.
        n_low_confidence_selected: Selected series whose sequence label is
            low-confidence.
        selected_subjects: Subject ids with a selected series (truncated).
        subjects_not_found: Ids of the ``subjects`` criterion that match no
            subject of the index (case and a ``sub-`` prefix are ignored).
        selected_table_markdown: The selected series as a table, ready to show.
        visit_requirements: Per ``require_in_visits`` item: ``requirement`` (as
            text), ``n_subjects`` meeting it on its own and
            ``n_subjects_without``; empty without that criterion.
        n_subjects_meeting_all_visit_requirements: Subjects meeting every item,
            or None.
        session_order: Only with ``session_index``: how the sessions of the
            selected subjects were ordered (by date, or by session label when a
            subject has a session without a date), or None.
        notice: Only when the stack rebuilt an out-of-date index or archived
            earlier results in this call: what to tell the user first.
        _render: Mandatory display instructions for this result.
    """

    summary: str
    questions: list[SelectionQuestion]
    next_step: str
    _render: str
    selection_path: str
    criteria_path: str
    index_path: str
    n_selected_series: int
    n_selected_sessions: int
    n_selected_sessions_repository_copies: int
    n_selected_subjects: int
    n_selected_derived: int
    n_localizers_held_back: int
    n_masks_held_back: int
    flow: list[dict[str, object]]
    dropped_as_unknown: dict[str, int]
    n_sessions_if_unknown_contrast_counted: int | None
    n_low_confidence_selected: int
    selected_subjects: list[str]
    subjects_not_found: list[str]
    selected_table_markdown: str
    visit_requirements: list[dict[str, object]]
    n_subjects_meeting_all_visit_requirements: int | None
    session_order: str | None


def _session_order(index_frame: pd.DataFrame, selected: pd.DataFrame, wanted: object) -> str:
    """How the sessions behind a ``session_index`` selection were ordered, as one sentence."""
    from medmcp_cohort.engine.dataset_index import col, rows

    subjects = set(col(selected, "subject_id").astype(str))
    numbered = rows(
        index_frame,
        col(index_frame, "subject_id").astype(str).isin(subjects)
        & col(index_frame, "session_index").notna(),
    )
    dated = (
        (col(numbered, "session_date").astype(str) != "")
        .groupby(col(numbered, "subject_id").astype(str))
        .all()
    )
    n_dated = int(dated.sum())
    n_label = len(dated) - n_dated
    parts = [
        f"{count} subject(s) by {basis}"
        for count, basis in (
            (n_dated, "session date"),
            (
                n_label,
                "session label (no date for every session; a time in the label such as "
                "week-12 or baseline / follow-up counts, else label order)",
            ),
        )
        if count
    ]
    text = "Sessions ordered per subject: " + "; ".join(parts or ["no subject selected"]) + "."
    positions = {str(item) for item in wanted} if isinstance(wanted, list) else set()  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    if {"first", "last"} <= positions:
        sessions = numbered.groupby(col(numbered, "subject_id").astype(str))["session_id"].nunique()
        single = int((sessions == 1).sum())
        if single:
            text += (
                f" {single} subject(s) have only one session, so their first and last "
                "session are the same session."
            )
    return text


def _review_roles(criteria: SeriesCriteria) -> str:
    """The ``roles`` argument to suggest for reviewing a selection made with *criteria*."""
    import json

    contrast = {"yes": "+contrast", "no": "-contrast"}.get(str(criteria.get("contrast", "")), "")
    sequences = [str(name) for name in criteria.get("sequence", []) if str(name) != "unknown"]
    roles: list[str] = [f"{name}{contrast}" for name in sequences]
    if not roles:
        for item in criteria.get("require_in_session", []):
            roles.append(item if isinstance(item, str) else "|".join(str(v) for v in item))
    if not roles:
        return "[<one role per pipeline input, e.g. 'T1', 'FLAIR'>]"
    return json.dumps(roles) + (
        " (one role per input; join alternatives that fill one input as 'T2|STIR')"
        if len(roles) > 1
        else ""
    )


def _selection_next_step(manifest: str, criteria: SeriesCriteria, n_questions: int) -> str:
    first = (
        f"First ask the user the {n_questions} question(s) in `questions` and wait for the "
        "answer (re-run select_series if they want those sessions). Then: "
        if n_questions
        else ""
    )
    return (
        f"{first}Show this list to the user and run review_selection(manifest_path="
        f"'{manifest}', roles={_review_roles(criteria)}). Nothing is confirmed until "
        "confirm_selection: do not call the list final or done, and do not copy or process "
        "its images before then (unless the user asked to run on every selected series)."
    )


def _question_lines(questions: list[SelectionQuestion]) -> str:
    return "".join(
        f"- {item['question']} Options: "
        + " / ".join(f"({n}) {option}" for n, option in enumerate(item["options"], start=1))
        + f" Sessions: {', '.join(item['sessions'])}"
        + (" …" if item["n_sessions"] > len(item["sessions"]) else "")
        + "\n"
        for item in questions
    )


def select_series(
    index_path: Path,
    criteria: SeriesCriteria,
    output_dir: Path | None = None,
    name: str = "selection",
) -> SelectSeriesResult:
    """Use this when asked to select, filter or list only certain scans, subjects or sessions.

    Examples: "only the coronal ones", "select the axial / sagittal series",
    "only FLAIR", "T1 with contrast", "who has T1 with contrast and FLAIR in one
    session", "only the first session / baseline", "first and last session per
    subject" (``session_index: ["first", "last"]``), "thin slices only", "3D
    only", "which subjects have both ...", "series called 'tumor seg'", "the pre-op
    study only", "who has a tumour segmentation pre-op and a residual
    segmentation intra-op". Filters the series index by structured criteria
    (sequence, contrast, plane / orientation, modality, 3D, slice thickness,
    session, subjects, collection, series description, study / visit
    description) and writes a manifest CSV of the selected series. Never
    filter by shell, grep or script, and never read the index CSV yourself:
    names in SeriesDescription or StudyDescription are matched by
    ``description`` / ``study_description`` and ``require_in_visits``.

    Reformatted and vendor-processed image series (MPR, "COR BODY") are selected
    like any other and marked ``is_derived``. Localizers / scouts / topograms and
    non-image objects (segmentation masks, reports, screenshots) are held back
    unless ``include_localizers`` / ``include_masks`` is true; the result says
    how many. Series whose value is unknown are excluded and counted unless
    ``unknown_policy`` says ``include`` for that field.

    Args:
        index_path: The dataset folder that was indexed (its ``.medmcp/`` index
            is used), or the ``series_index.csv`` written by ``index_dataset``.
        criteria: The conditions, e.g. ``{"plane": ["coronal"]}`` or
            ``{"sequence": ["T1"], "contrast": "yes", "require_in_session":
            ["T1+contrast", "FLAIR"]}``, or for "pre-op tumour segmentation
            and intra-op residual segmentation" ``{"require_in_visits":
            [{"study_description": "preop", "description": "tumor seg"},
            {"study_description": "intraop", "description": "tumor_residual
            seg"}]}``. Segmentations are masks: add ``"include_masks": true``
            to have them in the manifest (``require_in_visits`` counts them
            either way).
        output_dir: Optional; leave it out. Folder for the manifest, by default
            next to the index (``<dataset_dir>/.medmcp/``). Writing outside it is
            not permitted.
        name: Optional base name of the manifest file (default ``"selection"``).

    Returns:
        A :class:`SelectSeriesResult` with the manifest path and a step-by-step
        count of what each criterion removed.

    Raises:
        FileNotFoundError: If there is no index yet; run ``index_dataset`` first.
        ValueError: On an invalid criterion; the message names the valid values.
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in pandas, and importing it
    # eagerly would slow every startup handshake.
    import json
    import re
    from datetime import UTC, datetime

    from medmcp_cohort.engine.dataset_query import (
        load_index,
        markdown_table,
        select_from_index,
    )
    from medmcp_cohort.engine.index_upkeep import SELECTION_SUFFIXES, archive_previous
    from medmcp_cohort.engine.review import sha256_file
    from medmcp_cohort.engine.session_copies import repository_copies, unit_of
    from medmcp_cohort.engine.written import record_written

    source, notice = _fresh_index(index_path)
    index_frame = load_index(source)
    selection = select_from_index(index_frame, dict(criteria))
    out_dir = _writable_dir(
        Path(output_dir) if output_dir is not None else source.parent,
        "Pass output_dir=<a writable workspace folder> to select_series.",
    )
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "selection"
    selected = selection.selected
    # An earlier selection of this name (and its review / confirmation) is moved
    # away, never silently overwritten or left beside the new one.
    notice = " ".join(
        part
        for part in (
            notice,
            archive_previous(
                out_dir,
                stem,
                SELECTION_SUFFIXES,
                writes=("_series.csv", "_criteria.json"),
                what=f"selection '{stem}'",
                current=f"{stem}_series.csv next to this archive folder is the current selection",
            ),
        )
        if part
    )
    manifest = _save_csv(selected, out_dir / f"{stem}_series.csv")
    criteria_path = out_dir / f"{stem}_criteria.json"
    criteria_path.write_text(
        json.dumps(
            {
                "index_path": str(source.resolve()),
                # Lets review_selection tell whether the index changed since.
                "index_sha256": sha256_file(source),
                "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
                "criteria": selection.criteria,
                # The per-criterion counts, read back by flow_diagram.
                "flow": selection.flow,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    record_written(criteria_path)
    sessions = selected[["subject_id", "session_id"]].drop_duplicates()
    copies = repository_copies(index_frame)
    copy_sessions = {unit_of(row) for row in selected.to_dict("records") if unit_of(row) in copies}
    subjects = list(dict.fromkeys(selected["subject_id"].astype(str)))
    table_columns = [
        "subject_id",
        "session_id",
        "sequence",
        "contrast",
        "plane",
        "is_derived",
        "series_description",
    ]
    n_derived = int(selected["is_derived"].sum())
    held = [
        f"{count} matching {what} held back"
        for count, what in (
            (selection.n_localizers_held_back, "localizers"),
            (selection.n_masks_held_back, "masks / non-image objects"),
        )
        if count
    ]
    sentence = (
        f"{len(selected)} series selected from {len(subjects)} subjects "
        f"({len(sessions)} sessions), of which {n_derived} are derived (reformatted or "
        "vendor-processed) images" + ("; " + "; ".join(held) if held else "") + "."
    )
    if copy_sessions:
        sentence += (
            f" {len(copy_sessions)} of these sessions only hold copies of series stored in "
            "other sessions (e.g. converted Ref/ NIfTI next to In/ DICOM): the same "
            "acquisitions twice, so review_selection counts them once."
        )
    visit_counts = selection.visit_requirements
    if visit_counts:
        first = cast("dict[str, int]", visit_counts[0])
        n_considered = first["n_subjects"] + first["n_subjects_without"]
        sentence += (
            f" Of {n_considered} subjects, "
            + "; ".join(f"{item['n_subjects']} have {item['requirement']}" for item in visit_counts)
            + f"; {selection.n_subjects_meeting_all_visit_requirements} have all of these."
        )
    questions = [
        SelectionQuestion(
            filter=str(item["filter"]),
            question=str(item["question"]),
            options=[str(option) for option in cast("list[object]", item["options"])],
            n_sessions=int(cast("int", item["n_sessions"])),
            sessions=[str(v) for v in cast("list[object]", item["sessions"])],
            examples=[str(v) for v in cast("list[object]", item["examples"])],
        )
        for item in selection.questions
    ]
    next_step = _selection_next_step(str(manifest.resolve()), criteria, len(questions))
    session_order = (
        _session_order(index_frame, selected, selection.criteria["session_index"])
        if "session_index" in selection.criteria
        else None
    )
    if session_order:
        sentence += " " + session_order
    result = SelectSeriesResult(
        confirmed=False,
        summary=sentence,
        questions=questions,
        next_step=next_step,
        selection_path=str(manifest.resolve()),
        criteria_path=str(criteria_path.resolve()),
        index_path=str(source.resolve()),
        n_selected_series=len(selected),
        n_selected_sessions=len(sessions),
        n_selected_sessions_repository_copies=len(copy_sessions),
        n_selected_subjects=len(subjects),
        n_selected_derived=n_derived,
        n_localizers_held_back=selection.n_localizers_held_back,
        n_masks_held_back=selection.n_masks_held_back,
        flow=selection.flow,
        dropped_as_unknown=selection.dropped_unknown,
        n_sessions_if_unknown_contrast_counted=selection.n_sessions_if_unknown_contrast_counted,
        n_low_confidence_selected=int((selected["sequence_confidence"] == "low").sum()),
        selected_subjects=subjects[:_MAX_SUBJECTS],
        subjects_not_found=selection.subjects_not_found,
        selected_table_markdown=markdown_table(
            cast("pd.DataFrame", selected[table_columns]), _MAX_TABLE_ROWS
        ),
        visit_requirements=visit_counts,
        n_subjects_meeting_all_visit_requirements=(
            selection.n_subjects_meeting_all_visit_requirements
        ),
        session_order=session_order,
        _render=(
            "DISPLAY RULES — follow exactly. NOT CONFIRMED: this is a selection (all "
            "matching series), not a pick of one series per session and not a "
            "confirmation; never say 'confirmed' or 'selection is active' after it.\n"
            f"SAY THIS SENTENCE: {sentence}\n"
            + (
                "ASK THE USER these questions, word for word with their options, and wait "
                "for the answer before reviewing (the tool did not decide them):\n"
                + _question_lines(questions)
                if questions
                else ""
            )
            + f"NEXT STEP: {next_step}\n"
            "This one result is complete: do NOT call the tool again with the same "
            "criteria, open the CSV, use the shell or write a script.\n"
            "If a list is asked for, paste selected_table_markdown as it is and give "
            "selection_path for the full manifest. selected_subjects answers 'which "
            "subjects'.\n"
            "Derived series (is_derived) are reformats such as coronal MPRs; they are "
            "included on purpose. Offer exclude_derived=true for original acquisitions "
            "only, include_localizers=true for held-back localizers, include_masks=true "
            "for masks.\n"
            "Always state dropped_as_unknown: these series were left out because the "
            "value is unknown, not because it is known to differ. Offer to re-run with "
            "unknown_policy {'<field>': 'include'} if the user wants them.\n"
            "Mention n_low_confidence_selected when it is not 0.\n"
            "NAME WHO DROPPED OUT: for each flow step that removed subjects, name them "
            "(subjects_removed_ids) and the criterion that removed them, not only the "
            "count.\n"
            + (
                "VISIT REQUIREMENTS — the sentence above already gives subjects per item and "
                "for all items together; these are subject counts, not series counts.\n"
                if visit_counts
                else ""
            )
            + (
                f"Say that these requested subjects are not in the index: "
                f"{', '.join(selection.subjects_not_found)}.\n"
                if selection.subjects_not_found
                else ""
            )
            + "Only a pipeline that runs on EVERY selected series (each station, each "
            "series) may take selection_path directly. 'Pick / use one X per session' and "
            "any pipeline reading several series per session go through review_selection "
            "and then confirm_selection after the user answered; never roll out from this "
            "manifest directly."
        ),
    )
    tell(result, _findings(selected))
    announce(result, notice)
    return result


class QueryIndexResult(SelectionState):
    """Counts from the series index for a filter, optionally per group.

    Attributes:
        summary: One sentence with the totals, to be repeated to the user.
        index_path: The index that was queried.
        where: The filter as applied.
        group_by: The group fields.
        n_series: Matching series.
        n_sessions: Sessions with a matching series.
        n_subjects: Subjects with a matching series.
        n_groups: Groups (combinations of group_by values).
        groups_table_markdown: Series, sessions and subjects per group (largest
            first, truncated), ready to show.
        groups_path: CSV with every group.
        notice: Only when the stack rebuilt an out-of-date index or archived
            earlier results in this call: what to tell the user first.
        _render: Mandatory display instructions for this result.
    """

    summary: str
    _render: str
    index_path: str
    where: dict[str, list[str]]
    group_by: list[str]
    n_series: int
    n_sessions: int
    n_subjects: int
    n_groups: int
    groups_table_markdown: str
    groups_path: str | None


def query_index(
    index_path: Path,
    where: dict[str, str | list[str]] | None = None,
    group_by: list[str] | None = None,
    collection: str | None = None,
    output_dir: Path | None = None,
) -> QueryIndexResult:
    """Use this to count series, sessions or subjects by any index column, without a script.

    Examples: "how many series are called 'tumor seg', per study description",
    "subjects per scanner model", "how many sessions hold a sagittal STIR", "which
    series descriptions exist for FLAIR". Filters the series index by
    ``where`` and counts matching series, sessions and subjects, per
    combination of the ``group_by`` fields. Never grep or awk
    ``series_index.csv`` for these questions. It only counts: for "which series
    per session / visit", "pick one X per session" or "who has A and B", use
    ``select_series`` and then ``review_selection`` instead.

    Args:
        index_path: The indexed dataset folder or its ``series_index.csv``.
        where: ``{field: value or [alternatives]}``, all fields must hold.
            ``series_description``, ``study_description``, ``path`` and
            ``image_type`` match a case-insensitive substring or ``re:<regex>``;
            ``kernel`` and ``bids_entities`` too; other fields (``sequence``,
            ``contrast``, ``plane``, ``modality``, ``manufacturer``, ``model``,
            ``field_strength_t``, ``is_derived``, ``session_id``, ``visit_id``,
            ``study_relation``, ``session_date``, ``subject_id``, ``b_values``,
            ``n_b_values``, ``max_b_value``, ``images_per_position``,
            ``diffusion_role``, ``run``, ``acq``, ``ses`` ...) match exactly,
            ignoring case (``run``/``ses`` also ignore leading zeros).
        group_by: Optional; up to four fields, e.g. ``["study_description"]``,
            ``["sequence", "plane"]``, ``["session_date"]`` or, for which
            diffusion series hold which b-values, ``["sequence", "b_values"]``. Dates and times
            are ``session_date`` (``acquisition_date`` / ``study_date`` are read
            as it) and ``acquisition_time``.
        collection: Optional; restrict to one collection.
        output_dir: Optional; folder for the groups CSV (default next to the index).

    Returns:
        A :class:`QueryIndexResult`.

    Raises:
        ValueError: On an unknown field or an invalid pattern.
    """
    check_output_inside(output_dir, "output_dir")
    from medmcp_cohort.engine.dataset_query import (
        filter_collection,
        load_index,
        markdown_table,
    )
    from medmcp_cohort.engine.dataset_query import query_index as run_query

    source, notice = _fresh_index(index_path)
    frame = filter_collection(load_index(source), collection)
    result = run_query(frame, dict(where or {}), list(group_by or []))
    findings = _findings(result.matched if result.matched is not None else frame)
    groups_path: Path | None = None
    if result.group_by:
        out_dir = _writable_dir(
            Path(output_dir) if output_dir is not None else source.parent,
            "Pass output_dir=<a writable workspace folder> to query_index.",
        )
        groups_path = _save_csv(result.groups, out_dir / "query_groups.csv")
    filters = "; ".join(f"{key} = {' or '.join(values)}" for key, values in result.where.items())
    sentence = (
        f"{result.n_series} series in {result.n_sessions} sessions of {result.n_subjects} "
        f"subjects match{' ' + filters if filters else ' (no filter)'}"
        + (
            f", in {len(result.groups)} groups by {', '.join(result.group_by)}"
            if result.group_by
            else ""
        )
        + "."
    )
    result = QueryIndexResult(
        confirmed=False,
        summary=sentence,
        index_path=str(source.resolve()),
        where=result.where,
        group_by=result.group_by,
        n_series=result.n_series,
        n_sessions=result.n_sessions,
        n_subjects=result.n_subjects,
        n_groups=len(result.groups),
        groups_table_markdown=(
            markdown_table(result.groups, _MAX_TABLE_ROWS) if result.group_by else ""
        ),
        groups_path=None if groups_path is None else str(groups_path.resolve()),
        _render=(
            "DISPLAY RULES — follow exactly. Do not open the CSV, use the shell or write a "
            "script.\n"
            f"SAY THIS SENTENCE: {sentence}\n"
            "Show groups_table_markdown as it is when there is one and give groups_path. "
            "These are counts of index rows (series), their sessions and subjects; name "
            "query_index as their source. For a narrower question, call query_index again "
            "with a narrower where.\n"
            + (
                "This lists series per session; it does not pick one. If the question is "
                "which series to use per session or visit, do not answer from this table or "
                "query again: call select_series with these filters, then review_selection("
                "manifest_path=<selection_path>, roles=[...]), show the review and wait.\n"
                if {"session_id", "session_date"} & set(result.group_by)
                else ""
            )
            + "Counting is all this tool does: for 'which X per session', 'one X per "
            "session' or 'who has A and B', use select_series (require_in_session / "
            "require_in_visits) and review_selection instead of more query_index calls."
        ),
    )
    tell(result, findings)
    announce(result, notice)
    return result


class FindingCount(TypedDict):
    """How often one kind of finding occurred.

    Attributes:
        kind: The finding kind (e.g. ``sequence_name_vs_content``).
        severity: ``error``, ``warning`` or ``info``.
        n: Number of findings of this kind.
    """

    kind: str
    severity: str
    n: int


class CheckDatasetResult(SelectionState):
    """Discrepancies found in an indexed dataset.

    Attributes:
        summary: One sentence with the counts, to be repeated to the user.
        index_path: The index that was checked.
        collection: The collection the check was restricted to, or None.
        n_series_checked: Series checked.
        n_findings: Findings in total.
        by_severity: Findings per severity (error, warning, info).
        by_kind: Findings per kind, most severe first.
        protocol_notes: Sequence groups whose protocol varies as a whole
            (several scanners, drifting slice thickness ...), one sentence each.
        findings_table_markdown: The most severe findings as a table, ready to show.
        discrepancies_path: CSV with every finding: severity, kind, subject,
            session, series, path, what disagrees, both values, suggested action.
        stored_twice: Sessions holding acquisitions stored more than once (same
            SeriesNumber and AcquisitionTime under several SeriesInstanceUIDs, or
            files sharing one UID): subject, session, the number of acquisitions
            and examples. Every such session, not truncated.
        repeated_acquisitions: Sessions with repeated acquisitions (same protocol
            and position, other series number or time): a repeat, not a copy.
        notice: Only when the stack rebuilt an out-of-date index or archived
            earlier results in this call: what to tell the user first.
        _render: Mandatory display instructions for this result.
    """

    summary: str
    _render: str
    index_path: str
    collection: str | None
    n_series_checked: int
    n_findings: int
    by_severity: dict[str, int]
    by_kind: list[FindingCount]
    protocol_notes: list[str]
    findings_table_markdown: str
    discrepancies_path: str
    stored_twice: list[dict[str, str | int]]
    repeated_acquisitions: list[dict[str, str | int]]


def check_dataset(
    index_path: Path,
    collection: str | None = None,
    output_dir: Path | None = None,
    deep_check: bool = False,
) -> CheckDatasetResult:
    """Use this when asked to check a dataset: anything wrong, inconsistent or implausible?

    Finds discrepancies ("Unstimmigkeiten", plausibility, are the labels right,
    quality of the data) in an indexed folder, from the index alone:
    file or series names that contradict the image header (a ``_T2w`` file whose
    description says FLAIR, "cor" in the name of an axial series, contrast in
    the name but not in the tag); folder subject vs PatientID; sessions whose
    labels and dates disagree or share a date; sex or age that change between
    sessions; placeholder dates; protocol outliers and drift within a sequence;
    sessions missing a sequence most others have; missing sidecars or images,
    empty folders; missing instances, mixed orientations or irregular spacing
    inside a series; duplicate series; NIfTI headers contradicting their
    sidecar; masks whose grid (shape, spacing, orientation, origin) matches no
    image of their session; and, after ``identify_body_regions``, series whose
    header says one body region while the image clearly shows another. Nothing
    is changed or chosen; unknown values are not findings.

    It reads headers and metadata, not voxel content. Whether a mask or
    segmentation fits its image (shifted content, overlap, right structure) is
    checked by ``qc_segmentation`` of the medmcp-tptbox stack.

    Run ``index_dataset`` first. Offer this check to the user; on large
    datasets run it only when they agree.

    Args:
        index_path: The dataset folder that was indexed (its ``.medmcp/`` index
            is used), or the ``series_index.csv`` written by ``index_dataset``.
        collection: Optional. Check only one collection when the folder holds
            several (names are in ``collections`` of the index summary).
        output_dir: Optional; leave it out. Folder for ``discrepancies.csv``, by
            default next to the index (``<dataset_dir>/.medmcp/``). Writing
            outside it is not permitted.
        deep_check: Optional, default false. Also read every NIfTI file to the
            end: finds compressed files damaged inside (bad gzip CRC) and NaN or
            infinite voxels, which a header cannot show. Slow on large datasets;
            use it when the user asks for a thorough or integrity check.

    Returns:
        A :class:`CheckDatasetResult`: counts per kind and severity, the most
        severe findings as a table, and the path of the full CSV.

    Raises:
        FileNotFoundError: If there is no index yet; run ``index_dataset`` first.
        ValueError: If ``collection`` does not exist (valid names are listed).
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in pandas, and importing it
    # eagerly would slow every startup handshake.
    import json

    import pandas as pd

    from medmcp_cohort.engine.dataset_check import SEVERITY_ORDER, check_index
    from medmcp_cohort.engine.dataset_index import SUMMARY_FILENAME
    from medmcp_cohort.engine.dataset_query import (
        filter_collection,
        load_index,
        markdown_table,
    )

    source, notice = _fresh_index(index_path)
    frame = filter_collection(load_index(source), collection)
    problems_file = source.with_name("index_problems.csv")
    problems = (
        pd.read_csv(problems_file, dtype=str, keep_default_na=False)
        if problems_file.is_file()
        else None
    )
    dataset_dir: Path | None = None
    summary_file = source.with_name(SUMMARY_FILENAME)
    if summary_file.is_file():
        recorded = json.loads(summary_file.read_text(encoding="utf-8")).get("dataset_dir")
        dataset_dir = Path(recorded) if isinstance(recorded, str) else None
    from medmcp_cohort.engine.pixels import PIXEL_REGIONS_FILENAME

    pixels_file = source.with_name(PIXEL_REGIONS_FILENAME)
    pixels = (
        pd.read_csv(pixels_file, dtype={"series_uid": str, "path": str}, keep_default_na=False)
        if pixels_file.is_file()
        else None
    )
    result = check_index(
        frame,
        problems=problems,
        dataset_dir=dataset_dir,
        pixels=pixels,
        deep_check=deep_check,
        pixel_hints=_pixel_hints(source),
    )
    out_dir = _writable_dir(
        Path(output_dir) if output_dir is not None else source.parent,
        "Pass output_dir=<a writable workspace folder> to check_dataset.",
    )
    findings = result.findings
    path = _save_csv(findings, out_dir / "discrepancies.csv")

    by_severity = {
        severity: int((findings["severity"] == severity).sum()) for severity in SEVERITY_ORDER
    }
    tally: dict[tuple[str, str], int] = {}
    for kind, severity in zip(findings["kind"], findings["severity"], strict=True):
        tally[(str(kind), str(severity))] = tally.get((str(kind), str(severity)), 0) + 1
    by_kind = [
        FindingCount(kind=kind, severity=severity, n=n)
        for (kind, severity), n in sorted(
            tally.items(), key=lambda item: (SEVERITY_ORDER[item[0][1]], -item[1])
        )
    ]
    shown = cast(
        "pd.DataFrame", findings[["severity", "kind", "subject_id", "session_id", "series", "what"]]
    ).copy()
    shown["what"] = [
        text if len(text) <= _MAX_WHAT_CHARS else text[: _MAX_WHAT_CHARS - 1] + "…"
        for text in shown["what"].astype(str)
    ]
    table = markdown_table(shown, _MAX_FINDINGS_ROWS) if len(shown) else ""
    top = ", ".join(f"{item['n']} {item['kind']}" for item in by_kind[:4])
    sentence = (
        f"Checked {result.n_series_checked} series: {len(findings)} findings "
        f"({by_severity['error']} errors, {by_severity['warning']} warnings, "
        f"{by_severity['info']} notes)"
        + (f"; by kind, most severe first: {top}" if top else "")
        + "."
        if len(findings)
        else f"Checked {result.n_series_checked} series: no discrepancies found."
    )

    def per_session(kind: str, severity: str | None = None) -> list[dict[str, str | int]]:
        grouped: dict[tuple[str, str], list[str]] = {}
        for record in cast("list[dict[str, object]]", findings.to_dict("records")):
            if record["kind"] != kind or (severity is not None and record["severity"] != severity):
                continue
            unit = (str(record["subject_id"]), str(record["session_id"]))
            grouped.setdefault(unit, []).append(str(record["series"]))
        return [
            {
                "subject_id": subject,
                "session_id": session,
                "n_acquisitions": len(names),
                "examples": "; ".join(names[:3]),
            }
            for (subject, session), names in sorted(grouped.items())
        ]

    stored_twice = per_session("duplicate_series", "warning")
    repeated = per_session("repeated_series")
    stored_sentence = (
        f"{len(stored_twice)} session(s) hold {sum(int(i['n_acquisitions']) for i in stored_twice)}"
        " acquisition(s) stored more than once: "
        + ", ".join(f"{i['subject_id']} {i['session_id']}" for i in stored_twice)
        + "."
        if stored_twice
        else ""
    )
    result = CheckDatasetResult(
        confirmed=False,
        stored_twice=stored_twice,
        repeated_acquisitions=repeated,
        summary=sentence,
        index_path=str(source.resolve()),
        collection=collection or None,
        n_series_checked=result.n_series_checked,
        n_findings=len(findings),
        by_severity=by_severity,
        by_kind=by_kind,
        protocol_notes=result.protocol_notes[:_MAX_PROTOCOL_NOTES],
        findings_table_markdown=table,
        discrepancies_path=str(path.resolve()),
        _render=(
            "DISPLAY RULES — follow exactly. This one result is complete: do NOT call the "
            "tool again, open the CSV, use the shell or write a script.\n"
            f"SAY THIS SENTENCE: {sentence}\n"
            "Then show findings_table_markdown as it is (errors first) and give "
            "discrepancies_path for the full list with a suggested action per finding. "
            "Mention up to three protocol_notes if there are any.\n"
            + (
                f"STORED TWICE — say this: {stored_sentence} Copies of one acquisition count "
                "once (not as extra sessions or series). "
                if stored_twice
                else ""
            )
            + (
                f"{len(repeated)} session(s) have repeated acquisitions (repeated_acquisitions):"
                " those are repeats or rescans, not stored copies; keep the two apart.\n"
                if repeated
                else ("\n" if stored_twice else "")
            )
            + "These are findings, not verdicts: say that a person should look at the "
            "series, and do not rename, relabel, move or delete anything.\n"
            + (
                "pixel_hint rows are suggestions from an image model for series whose "
                "header says nothing ('header: unknown; pixels suggest FLAIR (0.91), "
                "unverified'): quote them that way, never as the sequence or region.\n"
                if bool((findings["kind"] == "pixel_hint").any())
                else ""
            )
            + "NEXT ACTION: ask whether the user wants to exclude flagged series "
            "(select_series) or go through the errors one by one."
        ),
    )
    announce(result, notice)
    return result


class BodyRegionResult(SelectionState):
    """Body regions recognised from the pixels."""

    summary: str
    _render: str
    n_series: int
    n_confident: int
    n_unsure: int
    n_unreadable: int
    regions: dict[str, int]
    header_vs_pixels_table: str
    pixel_regions_path: str


def identify_body_regions(
    index_path: Path,
    collection: str | None = None,
    max_series: int = 2000,
) -> BodyRegionResult:
    """Look at the images: which body region does each series show?

    For each image series in the index, one to three slices are shown to an image
    model (BiomedCLIP, on this machine, no network) that picks head, neck, chest,
    heart, breast, abdomen, pelvis, spine or extremity. A guess is kept only when
    the model is at least 0.8 sure (95 % right in testing); otherwise the series is
    "unsure". Use it when headers and names say nothing about the body part, or to
    check them: afterwards ``check_dataset`` reports series whose header says one
    region while the image clearly shows another. Takes about half a second per
    series on CPU.

    Args:
        index_path: The indexed dataset folder or its ``series_index.csv``.
        collection: Optional, one collection only.
        max_series: Stop after this many series (largest datasets).
    """
    import pandas as pd

    from medmcp_cohort.engine.dataset_query import (
        filter_collection,
        load_index,
        markdown_table,
    )
    from medmcp_cohort.engine.pixels import (
        PIXEL_REGION_COLUMNS,
        PIXEL_REGIONS_FILENAME,
        identify_regions,
    )

    source, notice = _fresh_index(index_path)
    frame = filter_collection(load_index(source), collection)
    keep = frame[
        (frame["is_localizer"].astype(str).str.lower() != "true")
        & (frame["object_kind"].astype(str).isin(["image", ""]))
    ]
    subset = cast("pd.DataFrame", keep.head(max_series))
    rows = [{str(k): str(v) for k, v in r.items()} for r in subset.to_dict(orient="records")]
    results = identify_regions(rows)
    table = pd.DataFrame(results, columns=pd.Index(PIXEL_REGION_COLUMNS))
    out_path = _save_csv(table, source.with_name(PIXEL_REGIONS_FILENAME))
    confident = table[table["status"] == "ok"]
    merged = subset.assign(
        pixel_region=table["pixel_region"].to_numpy(), status=table["status"].to_numpy()
    )
    merged["header_body_part"] = merged["body_part"].replace("", "(none)")
    counts = cast(
        "pd.Series",
        cast("pd.DataFrame", merged[merged["status"] == "ok"])
        .groupby(["header_body_part", "pixel_region"])
        .size(),
    )
    cross = counts.rename("series").reset_index().sort_values("series", ascending=False)
    n = len(table)
    summary = (
        f"Looked at {n} series: {len(confident)} with a confident body region, "
        f"{int((table['status'] == 'unsure').sum())} unsure, "
        f"{int((table['status'] == 'unreadable').sum())} without readable pixels."
    )
    result = BodyRegionResult(
        confirmed=False,
        summary=summary,
        n_series=n,
        n_confident=len(confident),
        n_unsure=int((table["status"] == "unsure").sum()),
        n_unreadable=int((table["status"] == "unreadable").sum()),
        regions={
            str(k): int(v)
            for k, v in cast("pd.Series", confident["pixel_region"]).value_counts().items()
        },
        header_vs_pixels_table=markdown_table(cross, 30) if len(cross) else "",
        pixel_regions_path=str(out_path),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Say the summary sentence, then paste header_vs_pixels_table as it is (header "
            "BodyPartExamined vs what the image shows). Say that guesses below 0.8 are left "
            "as unsure and that the image model can be wrong. Never present a pixel guess as "
            "the body part itself.\n"
            "NEXT ACTION: offer `check_dataset`, which now also reports series whose header "
            "and image disagree."
        ),
    )
    announce(result, notice)
    return result


class PixelSecondOpinionResult(SelectionState):
    """What the pixels suggest where the headers say nothing or are unsure."""

    summary: str
    _render: str
    available: bool
    n_looked_at: int
    n_sequence_hints: int
    n_region_hints: int
    statuses: dict[str, int]
    sequence_hints: dict[str, int]
    hint_threshold: float
    hints_table: str
    pixel_hints_path: str


def _hint_lines(index_csv: Path, frame: pd.DataFrame | None = None) -> list[str]:
    """One line per pixel hint of the index (within *frame*'s series, if given)."""
    from medmcp_cohort.engine.pixels import hint_text

    hints = _pixel_hints(index_csv)
    if hints is None:
        return []
    paths = None if frame is None else set(frame["path"].astype(str))
    lines: list[str] = []
    for hint in cast("list[dict[str, object]]", hints.to_dict("records")):
        if paths is not None and str(hint.get("path", "")) not in paths:
            continue
        if not hint.get("pixel_sequence_hint") and not (
            hint.get("pixel_region") and not hint.get("header_region")
        ):
            continue
        name = str(hint.get("series_description", "") or Path(str(hint.get("path", ""))).name)
        lines.append(
            f"{hint.get('subject_id', '')} {hint.get('session_id', '')} '{name}': "
            + hint_text(hint)
        )
    return lines


def _pixel_hints(index_csv: Path) -> pd.DataFrame | None:
    """The ``pixel_hints.csv`` next to an index, or None."""
    import pandas as pd

    from medmcp_cohort.engine.pixels import PIXEL_HINTS_FILENAME

    path = index_csv.with_name(PIXEL_HINTS_FILENAME)
    if not path.is_file():
        return None
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def pixel_second_opinion(
    index_path: Path,
    collection: str | None = None,
    max_series: int = 500,
) -> PixelSecondOpinionResult:
    """Ask the image model where the headers are silent: sequence hint and body region.

    Looks only at series that need it: MR image series whose sequence is
    ``unknown`` or low-confidence, and series whose header and name state no body
    region. One to three slices per series go to BiomedCLIP (on this machine, CPU,
    no network). For brain MR (header says head, or the image clearly shows a head)
    it suggests T1, T2 or FLAIR, only those three and only when the model is sure
    enough (probability >= 0.71; on 1,658 open brain MR series 837 of 842 such
    hints were right, and 57 % of T1/T2/FLAIR series got one); a DWI, ADC,
    STIR or PD look gives no hint. Body region as in ``identify_body_regions``.
    The result is a separate table
    (``pixel_hints.csv``, ``pixel_source = "pixels, unverified"``): the header
    labels in the index are never changed, and ``select_series`` still selects by
    header labels only. ``summarize_dataset``, ``review_selection`` and
    ``check_dataset`` show the hints as hints. About half a second per series.

    Args:
        index_path: The indexed dataset folder or its ``series_index.csv``.
        collection: Optional, one collection only.
        max_series: Look at no more than this many series.
    """
    import pandas as pd

    from medmcp_cohort.engine.dataset_query import (
        filter_collection,
        load_index,
        markdown_table,
    )
    from medmcp_cohort.engine.pixels import (
        HINT_STATUSES,
        PIXEL_HINT_COLUMNS,
        PIXEL_HINTS_FILENAME,
        SEQUENCE_HINT_MIN_P,
        hint_text,
        pixels_unavailable,
        second_opinion,
        wants_sequence_hint,
    )

    source, notice = _fresh_index(index_path)
    out_path = source.with_name(PIXEL_HINTS_FILENAME)
    unavailable = pixels_unavailable()
    if unavailable is not None:
        sentence = f"No second opinion: {unavailable}. The header labels stand as they are."
        result = PixelSecondOpinionResult(
            confirmed=False,
            summary=sentence,
            available=False,
            n_looked_at=0,
            n_sequence_hints=0,
            n_region_hints=0,
            statuses={},
            sequence_hints={},
            hint_threshold=SEQUENCE_HINT_MIN_P,
            hints_table="",
            pixel_hints_path="",
            _render=f"SAY THIS SENTENCE: {sentence}\nDo not try to install anything.",
        )
        announce(result, notice)
        return result
    from medmcp_cohort.engine.dataset_check import stated_region

    frame = filter_collection(load_index(source), collection)
    records = [{str(k): str(v) for k, v in r.items()} for r in frame.to_dict(orient="records")]
    wanted = [
        r
        for r in records
        if wants_sequence_hint(r)
        or (
            not stated_region(r)
            and r.get("object_kind", "image") in ("image", "")
            and r.get("is_localizer", "").lower() != "true"
        )
    ]
    results = second_opinion(wanted[:max_series])
    table = pd.DataFrame(results, columns=pd.Index(PIXEL_HINT_COLUMNS))
    _save_csv(table, out_path)
    statuses = {s: int((table["status"] == s).sum()) for s in HINT_STATUSES}
    hints = table[table["pixel_sequence_hint"] != ""]
    regions = table[(table["pixel_region"] != "") & (table["header_region"] == "")]
    shown = cast(
        "pd.DataFrame",
        table[(table["pixel_sequence_hint"] != "") | (table["pixel_region"] != "")],
    ).copy()
    shown["hint"] = [
        hint_text(r) for r in cast("list[dict[str, object]]", shown.to_dict("records"))
    ]
    n_skipped = max(0, len(wanted) - max_series)
    sentence = (
        f"Looked at {len(table)} series whose headers say nothing or are unsure: "
        f"{len(hints)} with a sequence hint (T1/T2/FLAIR, brain MR only), "
        f"{statuses['unsure']} unsure, {statuses['not_brain']} not brain MR (no sequence "
        f"hint), {len(regions)} with a body region the header lacks, "
        f"{statuses['unreadable']} unreadable"
        + (f"; {n_skipped} more not looked at (max_series)" if n_skipped else "")
        + ". All are pixels, unverified; the header labels are unchanged."
    )
    result = PixelSecondOpinionResult(
        confirmed=False,
        summary=sentence,
        available=True,
        n_looked_at=len(table),
        n_sequence_hints=len(hints),
        n_region_hints=len(regions),
        statuses=statuses,
        sequence_hints={
            str(k): int(v)
            for k, v in cast("pd.Series", hints["pixel_sequence_hint"]).value_counts().items()
        },
        hint_threshold=SEQUENCE_HINT_MIN_P,
        hints_table=markdown_table(
            cast("pd.DataFrame", shown[["subject_id", "session_id", "series_description", "hint"]]),
            _MAX_TABLE_ROWS,
        )
        if len(shown)
        else "",
        pixel_hints_path=str(out_path),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            f"SAY THIS SENTENCE: {sentence}\n"
            "Paste hints_table as it is. Every hint is a suggestion from an image model, "
            "shown next to the header value ('header: unknown; pixels suggest FLAIR (0.91), "
            "unverified'): never call a series FLAIR (or any sequence) because of a hint, "
            "never select, count or roll out by hints, and say that a person should look "
            "at the series to confirm.\n"
            "NEXT ACTION: summarize_dataset, review_selection and check_dataset now show "
            "these hints; offer check_dataset."
        ),
    )
    announce(result, notice)
    return result
