"""Tools: index an imaging dataset folder, describe it, and select series from it."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, cast

if TYPE_CHECKING:
    import pandas as pd

_MAX_PREVIEW = 10
_MAX_SUBJECTS = 60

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
    "localizer",
    "calibration",
    "segmentation",
    "CT",
    "XR",
    "PET",
    "other",
    "unknown",
]
PlaneName = Literal["axial", "coronal", "sagittal", "oblique"]
UnknownField = Literal[
    "sequence", "contrast", "plane", "modality", "is_3d", "slice_thickness_mm", "session_index"
]


class IndexDatasetResult(TypedDict):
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
        n_sessions: Distinct subject-sessions (timepoints, visits).
        n_series: Series (DICOM series or NIfTI images).
        sessions_per_subject: Minimum, median and maximum sessions per subject.
        n_subjects_with_2plus_sessions: Subjects with follow-up sessions.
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
        n_derived: Derived series (reformats, maps, masks).
        n_series_with_problems: Series carrying a note in their ``problems`` column.
        n_problems: Dataset-level problems recorded.
        problems: Dataset-level problems per kind.
        problem_examples: Up to three example paths per kind.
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
    n_series_with_problems: int
    n_problems: int
    problems: dict[str, int]
    problem_examples: dict[str, list[str]]
    _render: str


def _save_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write *frame* as CSV and return the path."""
    frame.to_csv(path, index=False)
    return path


def _writable_dir(folder: Path, hint: str) -> Path:
    """Create *folder*, turning a write failure into an instruction to pass output_dir."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_test"
        probe.touch()
        probe.unlink()
    except OSError as exc:
        raise PermissionError(f"cannot write into {folder} ({type(exc).__name__}). {hint}") from exc
    return folder


def index_dataset(dataset_dir: Path, output_dir: Path | None = None) -> IndexDatasetResult:
    """Use this when asked what is in a folder of scans: subjects, sessions, sequences, dates.

    Call it once, first, for ANY question about the contents of an imaging folder:
    what is in this folder, how many subjects / patients / sessions / timepoints /
    visits, which sequences (T1, T2, FLAIR, DWI, CT ...) exist, with or without
    contrast, in which orientation (axial, coronal, sagittal), on which dates,
    which scans are missing, or before you select / filter / pick "only the
    coronal ones". Never list folders or read headers by shell or script for
    these questions.

    Walks a folder holding DICOM, NIfTI (with or without JSON sidecars), BIDS or
    a mix, reads headers only (no pixel data), and writes ``series_index.csv``:
    one row per series with subject, session, session date, sequence, contrast,
    plane, voxel size, scanner, age and sex. Every derived label has an evidence
    column; what cannot be derived is ``unknown``, never guessed. Unreadable
    files are recorded, not fatal.

    Args:
        dataset_dir: Absolute path of the dataset folder.
        output_dir: Folder for the index. Default: ``<dataset_dir>/.medmcp/``.
            Pass a workspace folder when the dataset is read-only. Writing
            outside it is not permitted.

    Returns:
        An :class:`IndexDatasetResult`: counts plus the path of the index. The
        table itself is the CSV, not the returned JSON.

    Raises:
        NotADirectoryError: If ``dataset_dir`` is not a folder.
        PermissionError: If the index cannot be written; pass ``output_dir``.
    """
    # Imported here, not at module scope: this pulls in pandas, pydicom and
    # nibabel, and importing them eagerly would slow every startup handshake.
    import json

    import pandas as pd

    from medmcp_cohort.engine.dataset_index import (
        INDEX_DIRNAME,
        INDEX_FILENAME,
        SUMMARY_FILENAME,
        build_series_index,
        summarise_index,
    )

    root = Path(dataset_dir).resolve()
    build = build_series_index(root)
    out_dir = _writable_dir(
        Path(output_dir) if output_dir is not None else root / INDEX_DIRNAME,
        "Pass output_dir=<a writable workspace folder> to index_dataset.",
    )
    index_path = _save_csv(build.frame, out_dir / INDEX_FILENAME)
    summary = summarise_index(build, root, index_path.resolve())
    problems_path: Path | None = None
    if build.problems:
        problems_path = _save_csv(
            pd.DataFrame(
                [
                    {"kind": item.kind, "path": item.path, "detail": item.detail}
                    for item in build.problems
                ]
            ),
            out_dir / "index_problems.csv",
        )
    summary_path = out_dir / SUMMARY_FILENAME
    summary["summary_path"] = str(summary_path.resolve())
    summary["problems_path"] = None if problems_path is None else str(problems_path.resolve())
    summary_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    empty = summary["n_series"] == 0
    render = "DISPLAY RULES — follow exactly:\n" + (
        "No DICOM or NIfTI image was found in this folder. Say so and ask for the "
        "right folder; do not search by shell.\n"
        if empty
        else "Answer from these numbers only: n_subjects, n_sessions (timepoints), "
        "n_series, the sequences and planes counts, contrast counts and "
        "date_coverage. Say 'unknown' for unknown values "
        "(n_unknown_sequence, n_unknown_plane, n_unknown_contrast) and mention "
        "n_low_confidence_sequence and any problems; never fill gaps yourself.\n"
        "Do NOT list folders, read headers or write a script: the table is "
        "index_path.\n"
        "NEXT ACTION: for sessions per subject, dates, time between sessions, an "
        "availability table or missing scans call summarize_dataset(index_path); to "
        "pick series (only coronal, only FLAIR, T1 with contrast and FLAIR in one "
        "session) call select_series(index_path, criteria)."
    )
    return IndexDatasetResult(**summary, _render=render)  # type: ignore[typeddict-item]


class SummarizeDatasetResult(TypedDict):
    """Dataset description derived from the series index.

    Attributes:
        index_path: The index the summary was computed from.
        n_subjects: Distinct subjects.
        n_sessions: Distinct subject-sessions.
        n_series: Series in the index.
        sessions_per_subject: How many subjects have 1, 2, 3 ... sessions.
        n_subjects_with_2plus_sessions: Subjects with at least two sessions.
        n_sessions_with_date: Sessions with a usable date.
        n_sessions_without_date: Sessions without one.
        sequences: Series per sequence (``+contrast`` marks enhanced series).
        planes: Series per plane.
        modalities: Series per modality.
        scanners: Series per scanner (manufacturer, model, field strength).
        n_unknown_sequence: Series with unknown sequence.
        n_low_confidence_sequence: Series whose sequence label is low-confidence.
        n_unknown_plane: Series with unknown plane.
        n_unknown_contrast: Series with unknown contrast.
        n_series_not_in_a_session: Series that could not be assigned to a session.
        intervals_available: False when no interval between sessions can be computed.
        interval_note: What the intervals mean, or why there are none and where
            dates could come from.
        interval_days_all_consecutive: n, mean, median, min, max over all pairs of
            consecutive sessions (pandas ``describe``).
        interval_days_by_session_pair: The same per pair ("session 1 -> 2").
        intervals_preview: First rows of the per-subject interval table.
        sessions_path: CSV with one row per subject-session (date, index, series).
        availability_path: CSV subject x session x sequence (series counts).
        intervals_path: CSV with one row per pair of consecutive sessions.
        required: The parsed ``require`` list.
        n_sessions_with_all_required: Sessions holding every required sequence.
        n_sessions_missing_required: Sessions lacking at least one.
        n_subjects_with_all_required_in_one_session: Subjects with a complete session.
        n_subjects_without_a_complete_session: Subjects without one.
        sessions_with_each_required: Sessions holding each required sequence.
        requirement_note: How contrast is counted.
        missing_path: CSV listing each session and what it lacks.
        missing_preview: First rows of that table.
        _render: Mandatory display instructions for this result.
    """

    index_path: str
    n_subjects: int
    n_sessions: int
    n_series: int
    sessions_per_subject: dict[str, int]
    n_subjects_with_2plus_sessions: int
    n_sessions_with_date: int
    n_sessions_without_date: int
    sequences: dict[str, int]
    planes: dict[str, int]
    modalities: dict[str, int]
    scanners: dict[str, int]
    n_unknown_sequence: int
    n_low_confidence_sequence: int
    n_unknown_plane: int
    n_unknown_contrast: int
    n_series_not_in_a_session: int
    intervals_available: bool
    interval_note: str
    interval_days_all_consecutive: NotRequired[dict[str, int | float]]
    interval_days_by_session_pair: NotRequired[dict[str, dict[str, int | float]]]
    intervals_preview: list[dict[str, Any]]
    sessions_path: str
    availability_path: str
    intervals_path: str
    required: NotRequired[list[str]]
    n_sessions_with_all_required: NotRequired[int]
    n_sessions_missing_required: NotRequired[int]
    n_subjects_with_all_required_in_one_session: NotRequired[int]
    n_subjects_without_a_complete_session: NotRequired[int]
    sessions_with_each_required: NotRequired[dict[str, int]]
    requirement_note: NotRequired[str]
    missing_path: NotRequired[str]
    missing_preview: NotRequired[list[dict[str, Any]]]
    _render: str


def summarize_dataset(
    index_path: Path,
    require: list[str] | None = None,
    output_dir: Path | None = None,
) -> SummarizeDatasetResult:
    """Use this when asked how many sessions, how far apart they are, or which scans are missing.

    Answers, from the series index only: how many subjects and sessions
    (timepoints, visits) and on which dates; the time between sessions / how far
    apart session 1 and 2 are / follow-up interval, per subject and on average;
    which sequences each subject and session has (availability table, contrast
    marked); how many axial, coronal and sagittal series; which scanners and
    modalities; and which subjects or sessions are missing a required scan.
    Statistics (n, mean, median, min, max) come from pandas, never from you.

    If no session has a usable date it says so and names where dates could come
    from; it never invents an interval.

    Args:
        index_path: The ``series_index.csv`` written by ``index_dataset``, or the
            dataset folder itself (its ``.medmcp/`` index is used).
        require: Sequences every session should have, e.g.
            ``["FLAIR", "T1+contrast"]``. Append ``+contrast`` for
            contrast-enhanced, ``-contrast`` for explicitly unenhanced.
        output_dir: Folder for the tables. Default: next to the index
            (``<dataset_dir>/.medmcp/``). Writing outside it is not permitted.

    Returns:
        A :class:`SummarizeDatasetResult`: small figures plus the paths of the
        tables (sessions, availability, intervals, missing).

    Raises:
        FileNotFoundError: If there is no index yet; run ``index_dataset`` first.
        ValueError: If ``require`` names an unknown sequence (valid names listed).
    """
    # Imported here, not at module scope: this pulls in pandas, and importing it
    # eagerly would slow every startup handshake.
    from medmcp_cohort.engine.dataset_query import load_index, resolve_index_path, summarize_index

    source = resolve_index_path(index_path)
    summary = summarize_index(load_index(source), require or [])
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
    preview_columns = ["subject_id", "from_session", "to_session", "interval_days"]
    facts["intervals_preview"] = (
        cast("pd.DataFrame", summary.intervals[preview_columns])
        .head(_MAX_PREVIEW)
        .to_dict("records")
    )
    if require:
        facts["missing_path"] = str(
            _save_csv(summary.missing, out_dir / "missing_required.csv").resolve()
        )
        facts["missing_preview"] = summary.missing.astype(str).head(_MAX_PREVIEW).to_dict("records")
    facts["_render"] = (
        "DISPLAY RULES — follow exactly:\n"
        "Report n_subjects, n_sessions and sessions_per_subject. Quote statistics "
        "exactly as returned (interval_days_*: n, mean, median, min, max, in days); do "
        "NOT compute, average or convert anything yourself.\n"
        "If intervals_available is false, say that the time between sessions cannot be "
        "determined and repeat interval_note (it names where dates could come from). "
        "Never estimate an interval.\n"
        "For per-subject values point to intervals_path / sessions_path / "
        "availability_path (CSV tables the user can open); show intervals_preview only "
        "as the first rows, marked as such.\n"
        "Report unknown counts as unknown (n_unknown_sequence, n_unknown_plane, "
        "n_unknown_contrast) and mention n_low_confidence_sequence. If 'required' is "
        "present, report n_subjects_with_all_required_in_one_session and "
        "n_sessions_missing_required and repeat requirement_note.\n"
        "NEXT ACTION: to pick series or subjects by sequence, contrast, plane or "
        "session call select_series(index_path, criteria); do not filter by script."
    )
    return SummarizeDatasetResult(**facts)  # type: ignore[typeddict-item]


class SeriesCriteria(TypedDict, total=False):
    """Conditions for ``select_series``; all given conditions must hold.

    Attributes:
        sequence: Keep series with one of these sequences, e.g. ``["FLAIR"]``.
        contrast: ``"yes"`` for contrast-enhanced, ``"no"`` for explicitly
            unenhanced series.
        plane: Keep series in one of these planes (orientation), e.g.
            ``["coronal"]``. ``oblique`` is more than 30 degrees off every axis.
        modality: Keep these DICOM modalities, e.g. ``["MR"]`` or ``["CT"]``.
        is_3d: True for 3D acquisitions, False for 2D.
        min_slice_thickness_mm: Smallest slice thickness to keep.
        max_slice_thickness_mm: Largest slice thickness to keep.
        session_index: Keep these sessions per subject; 1 is the first session.
        subjects: Keep only these subject ids.
        require_in_session: Keep only series from sessions that hold ALL of
            these, e.g. ``["T1+contrast", "FLAIR"]`` (``+contrast`` /
            ``-contrast`` after the sequence).
        include_localizers: Keep localizers/scouts (excluded by default).
        include_derived: Keep derived series such as reformats (MPR), maps and
            masks (excluded by default).
        unknown_policy: Per field, ``"exclude"`` (default) or ``"include"`` series
            whose value is unknown, e.g. ``{"contrast": "include"}``.
    """

    sequence: list[SequenceName]
    contrast: Literal["yes", "no"]
    plane: list[PlaneName]
    modality: list[str]
    is_3d: bool
    min_slice_thickness_mm: float
    max_slice_thickness_mm: float
    session_index: list[int]
    subjects: list[str]
    require_in_session: list[str]
    include_localizers: bool
    include_derived: bool
    unknown_policy: dict[UnknownField, Literal["exclude", "include"]]


class SelectSeriesResult(TypedDict):
    """Result of selecting series from the index.

    Attributes:
        selection_path: CSV manifest of the selected series (index rows, with paths).
        criteria_path: JSON file with the criteria as applied, for reproducibility.
        index_path: The index the selection was made from.
        n_selected_series: Selected series.
        n_selected_sessions: Sessions with at least one selected series.
        n_selected_subjects: Subjects with at least one selected series.
        flow: One entry per criterion: series/sessions/subjects left, how many it
            removed and how many of those were dropped as unknown.
        dropped_as_unknown: Series dropped because a value was unknown, per field.
        n_matching_if_localizers_and_derived_included: Series that would match
            without the default exclusion of localizers and derived series.
        n_sessions_if_unknown_contrast_counted: Sessions that would satisfy
            ``require_in_session`` if unknown contrast counted, or None.
        n_low_confidence_selected: Selected series whose sequence label is
            low-confidence.
        selected_subjects: Subject ids with a selected series (truncated).
        selected_preview: First selected series (subject, session, sequence,
            contrast, plane, description).
        _render: Mandatory display instructions for this result.
    """

    selection_path: str
    criteria_path: str
    index_path: str
    n_selected_series: int
    n_selected_sessions: int
    n_selected_subjects: int
    flow: list[dict[str, object]]
    dropped_as_unknown: dict[str, int]
    n_matching_if_localizers_and_derived_included: int
    n_sessions_if_unknown_contrast_counted: int | None
    n_low_confidence_selected: int
    selected_subjects: list[str]
    selected_preview: list[dict[str, Any]]
    _render: str


def select_series(
    index_path: Path,
    criteria: SeriesCriteria,
    output_dir: Path | None = None,
    name: str = "selection",
) -> SelectSeriesResult:
    """Use this when asked to select, filter or list only certain scans, subjects or sessions.

    Examples: "only the coronal ones", "select the axial / sagittal series",
    "only FLAIR", "T1 with contrast", "who has T1 with contrast and FLAIR in one
    session", "only the first session / baseline", "thin slices only", "3D only",
    "which subjects have both ...". Filters the series index by structured
    criteria (sequence, contrast, plane / orientation, modality, 3D, slice
    thickness, session, subjects) and writes a manifest CSV of the selected
    series. Never filter by shell or script.

    Localizers and derived series (reformats, maps, masks) are excluded unless
    ``include_localizers`` / ``include_derived`` is true; the result says how
    many would otherwise match. Series whose value is unknown are excluded and
    counted unless ``unknown_policy`` says ``include`` for that field.

    Args:
        index_path: The ``series_index.csv`` written by ``index_dataset``, or the
            dataset folder itself (its ``.medmcp/`` index is used).
        criteria: The conditions, e.g. ``{"plane": ["coronal"]}`` or
            ``{"sequence": ["T1"], "contrast": "yes", "require_in_session":
            ["T1+contrast", "FLAIR"]}``.
        output_dir: Folder for the manifest. Default: next to the index
            (``<dataset_dir>/.medmcp/``). Writing outside it is not permitted.
        name: Base name of the manifest file (default ``"selection"``).

    Returns:
        A :class:`SelectSeriesResult` with the manifest path and a step-by-step
        count of what each criterion removed.

    Raises:
        FileNotFoundError: If there is no index yet; run ``index_dataset`` first.
        ValueError: On an invalid criterion; the message names the valid values.
    """
    # Imported here, not at module scope: this pulls in pandas, and importing it
    # eagerly would slow every startup handshake.
    import json
    import re

    from medmcp_cohort.engine.dataset_query import (
        load_index,
        resolve_index_path,
        select_from_index,
    )

    source = resolve_index_path(index_path)
    selection = select_from_index(load_index(source), dict(criteria))
    out_dir = _writable_dir(
        Path(output_dir) if output_dir is not None else source.parent,
        "Pass output_dir=<a writable workspace folder> to select_series.",
    )
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "selection"
    selected = selection.selected
    manifest = _save_csv(selected, out_dir / f"{stem}_series.csv")
    criteria_path = out_dir / f"{stem}_criteria.json"
    criteria_path.write_text(
        json.dumps({"index_path": str(source.resolve()), "criteria": selection.criteria}, indent=1)
        + "\n",
        encoding="utf-8",
    )
    sessions = selected[["subject_id", "session_id"]].drop_duplicates()
    subjects = list(dict.fromkeys(selected["subject_id"].astype(str)))
    preview_columns = [
        "subject_id",
        "session_id",
        "sequence",
        "contrast",
        "plane",
        "series_description",
    ]
    preview = cast("pd.DataFrame", selected[preview_columns]).head(_MAX_PREVIEW).to_dict("records")
    hidden = selection.n_matching_if_localizers_and_derived_included - len(selected)
    return SelectSeriesResult(
        selection_path=str(manifest.resolve()),
        criteria_path=str(criteria_path.resolve()),
        index_path=str(source.resolve()),
        n_selected_series=len(selected),
        n_selected_sessions=len(sessions),
        n_selected_subjects=len(subjects),
        flow=selection.flow,
        dropped_as_unknown=selection.dropped_unknown,
        n_matching_if_localizers_and_derived_included=(
            selection.n_matching_if_localizers_and_derived_included
        ),
        n_sessions_if_unknown_contrast_counted=selection.n_sessions_if_unknown_contrast_counted,
        n_low_confidence_selected=int((selected["sequence_confidence"] == "low").sum()),
        selected_subjects=subjects[:_MAX_SUBJECTS],
        selected_preview=preview,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report n_selected_series, n_selected_sessions and n_selected_subjects, then "
            "the flow: for each criterion how many series it removed. The full list is "
            "selection_path (a CSV the user can open); selected_preview and "
            "selected_subjects are only the first entries.\n"
            "Always state dropped_as_unknown: these series were left out because the "
            "value is unknown, not because it is known to differ. Offer to re-run with "
            "unknown_policy {'<field>': 'include'} if the user wants them.\n"
            + (
                f"IMPORTANT: {hidden} more series match but are localizers or derived "
                "series (reformats, maps, masks), excluded by default. Say so, and "
                "re-run with include_localizers / include_derived set to true if the "
                "user wants them (reformatted coronal or sagittal series are derived).\n"
                if hidden > 0
                else ""
            )
            + "Mention n_low_confidence_selected when it is not 0. Do NOT re-filter, "
            "count or list files by shell or script.\n"
            "NEXT ACTION: hand selection_path to the pipeline or batch step the user "
            "asked for, or ask the user to confirm the selection."
        ),
    )
