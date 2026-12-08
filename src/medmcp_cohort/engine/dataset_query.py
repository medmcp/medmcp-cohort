"""Answer questions from a series index: summaries, intervals and selection.

Everything here works on ``series_index.csv`` alone, never on the images. Counts,
pivots, date differences and summary statistics are pandas calls; this module
only chooses which rows and columns go into them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd

from medmcp_cohort.engine.dataset_index import (
    INDEX_COLUMNS,
    INDEX_DIRNAME,
    INDEX_FILENAME,
    INDEX_SCHEMA_VERSION,
    LABEL_UNIT_DAYS,
    OPTIONAL_COLUMNS,
    SUMMARY_FILENAME,
    TABLES_FILENAME,
    col,
    collection_breakdown,
    natural_key,
    natural_rank,
    rows,
    same_day_studies,
)
from medmcp_cohort.engine.index_freshness import index_staleness
from medmcp_cohort.engine.series_rules import SEQUENCE_LABELS
from medmcp_cohort.engine.table_inventory import is_plain_age

PLANES: Final = ("axial", "coronal", "sagittal", "oblique", "mixed")
CONTRAST_VALUES: Final = ("yes", "no")
UNKNOWN_POLICIES: Final = ("exclude", "include")
#: Fields whose value can be unknown, and therefore take an ``unknown_policy``.
UNKNOWN_FIELDS: Final = (
    "sequence",
    "contrast",
    "plane",
    "modality",
    "is_3d",
    "slice_thickness_mm",
    "session_index",
)
CRITERIA_KEYS: Final = (
    "sequence",
    "contrast",
    "plane",
    "modality",
    "description",
    "study_description",
    "is_3d",
    "min_slice_thickness_mm",
    "max_slice_thickness_mm",
    "session_index",
    "subjects",
    "collection",
    "run",
    "acq",
    "min_b_value",
    "require_in_session",
    "require_in_visits",
    "include_localizers",
    "include_masks",
    "exclude_derived",
    "unknown_policy",
)

#: Keys of one ``require_in_visits`` item: what one series of the subject must match.
VISIT_ITEM_KEYS: Final = ("description", "study_description", "sequence", "modality")
#: Index columns ``summarize_dataset(group_by=...)`` can count by.
GROUP_BY_FIELDS: Final = ("study_description", "session_id")
#: Prefix that makes a text pattern a regular expression instead of a substring.
REGEX_PREFIX: Final = "re:"

_MAX_LISTED = 12
_MAX_HINT_TABLES = 4

_NUMERIC = (
    "session_index",
    "days_since_first_session",
    "obliquity_deg",
    "voxel_x_mm",
    "voxel_y_mm",
    "voxel_z_mm",
    "slice_thickness_mm",
    "tr_ms",
    "te_ms",
    "ti_ms",
    "field_strength_t",
    "age_at_scan",
    "n_orientations",
    "instance_gaps",
    "slice_spacing_spread_mm",
)
_SEQUENCE_BY_LOWER = {label.lower(): label for label in SEQUENCE_LABELS}
_SEQUENCE_ALIASES = {"t1w": "T1", "t2w": "T2", "t2*": "T2star", "pdw": "PD", "fmri": "bold"}
_WITH_CONTRAST = re.compile(
    r"^(?P<seq>.+?)\s*(?:\+\s*(?:c|ce|contrast|gd|gad|km)|\s+with\s+contrast|\s+post)$", re.I
)
_WITHOUT_CONTRAST = re.compile(
    r"^(?P<seq>.+?)\s*(?:-\s*(?:c|contrast)|\s+without\s+contrast|\s+no\s+contrast|\s+pre|\s+native?)$",
    re.I,
)
_GLUED_CONTRAST = re.compile(r"^(?P<seq>t1|t2|flair)w?(?:c|ce|gd|km)$", re.I)


def _listed(values: object) -> str:
    """Criteria values as people write them in a flow box: ``T1+contrast, T2``."""
    if isinstance(values, (list, tuple, set)):
        return ", ".join(str(v) for v in values)  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    return str(values)


def resolve_index_path(index_path: str | Path) -> Path:
    """Find ``series_index.csv`` from an index path or a dataset folder.

    Args:
        index_path: The index CSV, the ``.medmcp`` folder, or the dataset folder
            that was indexed.

    Returns:
        The path of the index CSV.

    Raises:
        FileNotFoundError: If there is no index yet; the message names
            ``index_dataset`` as the tool that creates it.
    """
    path = Path(index_path)
    if path.is_file():
        return path
    candidates = [path / INDEX_DIRNAME / INDEX_FILENAME, path / INDEX_FILENAME]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"no series index found at {path} (looked for {candidates[0]}). Run "
        f"index_dataset(dataset_dir='{path}') first, then pass the dataset folder or the "
        "returned index_path."
    )


class StaleIndexError(ValueError):
    """The index was written by other indexing rules or before the folder changed."""


def check_fresh(index_csv: Path) -> None:
    """Refuse an index that no longer matches this stack's rules or its folder.

    Raises:
        StaleIndexError: Naming what changed and the ``index_dataset`` call that
            rebuilds the index.
    """
    reason = index_staleness(index_csv, SUMMARY_FILENAME, INDEX_SCHEMA_VERSION)
    if not reason:
        return
    dataset_dir = index_csv.parent
    try:
        summary = json.loads(index_csv.with_name(SUMMARY_FILENAME).read_text(encoding="utf-8"))
        dataset_dir = Path(str(summary.get("dataset_dir") or dataset_dir))
    except (OSError, ValueError):
        pass
    default_dir = dataset_dir / INDEX_DIRNAME
    output = "" if index_csv.parent == default_dir else f", output_dir='{index_csv.parent}'"
    raise StaleIndexError(
        f"the index {index_csv} is stale: {reason}. Nothing was computed from it. Re-run "
        f"index_dataset(dataset_dir='{dataset_dir}'{output}), then repeat this call with the "
        "new index_path. Say so to the user instead of answering from the old index."
    )


def load_index(index_path: str | Path) -> pd.DataFrame:
    """Read a series index with typed numeric and boolean columns.

    Text columns keep empty strings (not NaN) so ``unknown`` and "not recorded"
    stay distinguishable.

    Args:
        index_path: Path to ``series_index.csv`` or to the indexed dataset folder.

    Returns:
        The index as a DataFrame.

    Raises:
        FileNotFoundError: If no index exists there.
        StaleIndexError: If the index is older than the indexing rules or the folder.
        ValueError: If the file is not a series index.
    """
    path = resolve_index_path(index_path)
    if path.name == INDEX_FILENAME:
        check_fresh(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in OPTIONAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    missing = [column for column in INDEX_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{path} is not a current series index (missing columns: {missing}). Re-run "
            "index_dataset on the dataset folder."
        )
    for column in _NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["session_index"] = col(frame, "session_index").astype("Int64")
    for column in ("is_localizer", "is_derived"):
        frame[column] = frame[column] == "True"
    flags = {"True": True, "False": False}
    frame["is_3d"] = pd.array([flags.get(str(v)) for v in col(frame, "is_3d")], dtype="boolean")
    return frame


def parse_requirement(text: str) -> tuple[str, str | None]:
    """Parse ``"FLAIR"``, ``"T1+contrast"`` or ``"T1-contrast"`` into its parts.

    Args:
        text: A sequence name, optionally followed by ``+contrast`` (``+C``) for
            contrast-enhanced or ``-contrast`` for explicitly unenhanced.

    Returns:
        ``(sequence, contrast)`` where contrast is ``"yes"``, ``"no"`` or None
        (any contrast state).

    Raises:
        ValueError: If the sequence is not a known label; valid labels are named.
    """
    raw = text.strip()
    contrast: str | None = None
    name = raw
    for pattern, value in (
        (_WITH_CONTRAST, "yes"),
        (_WITHOUT_CONTRAST, "no"),
        (_GLUED_CONTRAST, "yes"),
    ):
        match = pattern.match(raw)
        if match is not None:
            name, contrast = match.group("seq").strip(), value
            break
    key = name.lower()
    label = _SEQUENCE_BY_LOWER.get(key) or _SEQUENCE_ALIASES.get(key)
    if label is None:
        raise ValueError(
            f"unknown sequence {name!r} in requirement {text!r}. Valid sequences: "
            f"{', '.join(SEQUENCE_LABELS)}; append '+contrast' or '-contrast' "
            "(e.g. 'T1+contrast')."
        )
    return label, contrast


#: Contrast state of a bare sequence read as the unenhanced one: 'no' or unknown.
_NOT_ENHANCED: Final = "not-yes"
#: One requirement: any of these (sequence, contrast) pairs satisfies it.
Requirement = list[tuple[str, str | None]]
_ALTERNATIVES = re.compile(r"\s*\|\s*|\s+or\s+", re.IGNORECASE)


def split_alternatives(item: object) -> list[str]:
    """The alternatives of ``"T2|STIR"``, ``"T2 or STIR"`` or ``["T2", "STIR"]``, stripped."""
    if isinstance(item, (list, tuple)):
        parts = [str(part) for part in cast("Sequence[object]", item)]
    else:
        parts = _ALTERNATIVES.split(str(item).strip())
    return [part.strip() for part in parts if part.strip()]


def parse_requirement_group(item: object) -> Requirement:
    """Parse one requirement that alternatives may satisfy.

    ``"FLAIR"`` is one sequence; ``["T2", "STIR"]``, ``"T2|STIR"`` and
    ``"T2 or STIR"`` are satisfied by either sequence. Each alternative uses the
    notation of :func:`parse_requirement` (``"T1+contrast"``).

    Args:
        item: A string or a list of strings.

    Returns:
        The alternatives as ``(sequence, contrast)`` pairs.

    Raises:
        ValueError: On an empty requirement or an unknown sequence.
    """
    parts = split_alternatives(item)
    if not parts:
        raise ValueError(
            f"empty requirement {item!r}: name a sequence, e.g. 'FLAIR', or alternatives "
            "as a list, e.g. ['T2', 'STIR']"
        )
    return [parse_requirement(part) for part in parts]


def resolve_bare_contrast(requirements: list[Requirement]) -> tuple[list[Requirement], list[str]]:
    """Read a bare sequence next to the same sequence with a contrast state as the other state.

    ``["T1", "T1+contrast", "T2", "FLAIR"]`` asks for an unenhanced T1 and an
    enhanced one; counting the bare ``T1`` as "any T1" let the enhanced series
    fill both (LUMIERE: 637 sessions "with T1" where 617 have an unenhanced T1,
    603 "with all four" instead of 599). ``review_selection`` reads roles the
    same way.

    Returns:
        The requirements, and a note per requirement that was reread.
    """
    explicit: dict[str, set[str]] = {}
    for group in requirements:
        for sequence, contrast in group:
            if contrast is not None:
                explicit.setdefault(sequence, set()).add(contrast)
    out: list[Requirement] = []
    notes: list[str] = []
    for group in requirements:
        if len(group) == 1 and group[0][1] is None and len(explicit.get(group[0][0], ())) == 1:
            sequence = group[0][0]
            # Not enhanced: 'no', or unknown (NIfTI without tags), as review_selection reads it.
            other = _NOT_ENHANCED if next(iter(explicit[sequence])) == "yes" else "yes"
            out.append([(sequence, other)])
            notes.append(
                f"'{sequence}' read as {_requirement_label(sequence, other)} because "
                f"{_requirement_label(sequence, 'yes' if other != 'yes' else 'no')} is also "
                "required"
                + (" (series with unknown contrast count as unenhanced)" if other != "yes" else "")
            )
        else:
            out.append(group)
    return out, notes


def _requirement_label(sequence: str, contrast: str | None) -> str:
    return (
        sequence
        + {"yes": "+contrast", "no": "-contrast", _NOT_ENHANCED: "-contrast", None: ""}[contrast]
    )


def requirement_text(group: Requirement) -> str:
    """``T2 or STIR`` for alternatives, ``T1+contrast`` for a single sequence."""
    return " or ".join(_requirement_label(*item) for item in group)


def _canonical_requirement(group: Requirement) -> str | list[str]:
    """A requirement as stored in the criteria: a string, or a list of alternatives."""
    labels = list(dict.fromkeys(_requirement_label(*item) for item in group))
    return labels[0] if len(labels) == 1 else labels


def _requirement_mask(
    frame: pd.DataFrame, group: Requirement, *, count_unknown: bool = False
) -> pd.Series:
    """Rows satisfying any alternative of *group*."""
    mask = pd.Series(False, index=frame.index)
    for sequence, contrast in group:
        match = col(frame, "sequence") == sequence
        if contrast == _NOT_ENHANCED:
            match &= col(frame, "contrast") != "yes"
        elif contrast is not None:
            allowed = [contrast, "unknown"] if count_unknown else [contrast]
            match &= col(frame, "contrast").isin(allowed)
        mask |= match
    return mask


def parse_text_patterns(value: object, key: str) -> list[str]:
    """Validate the text patterns of a ``description`` / ``study_description`` criterion.

    Args:
        value: One pattern or a list of them. A pattern is a case-insensitive
            substring (``"tumor seg"``), or a regular expression after ``re:``
            (``"re:^tumou?r seg"``), searched case-insensitively.
        key: The criterion name, for error messages.

    Returns:
        The patterns, stripped, in the given order.

    Raises:
        ValueError: On an empty pattern list or an invalid regular expression.
    """
    raw = _as_list(value, key)
    patterns = [str(item).strip() for item in raw if str(item).strip()]
    if not patterns:
        raise ValueError(
            f"{key} needs at least one text, e.g. ['tumor seg'] (case-insensitive substring) "
            "or ['re:^t1.*post'] (regular expression after 're:')"
        )
    for pattern in patterns:
        if pattern.lower().startswith(REGEX_PREFIX):
            try:
                re.compile(pattern[len(REGEX_PREFIX) :])
            except re.error as exc:
                raise ValueError(
                    f"invalid regular expression in {key}: {pattern!r} ({exc})"
                ) from exc
    return patterns


def text_mask(values: pd.Series, patterns: Sequence[str]) -> pd.Series:
    """Rows whose text matches any of *patterns* (substring, or regex after ``re:``)."""
    text = values.astype(str)
    lower = text.str.lower()
    mask = pd.Series(False, index=values.index)
    for pattern in patterns:
        if pattern.lower().startswith(REGEX_PREFIX):
            regex = re.compile(pattern[len(REGEX_PREFIX) :], re.IGNORECASE)
            found = [regex.search(item) is not None for item in text]
            mask |= pd.Series(found, index=values.index, dtype=bool)
        else:
            mask |= lower.str.contains(pattern.lower(), regex=False)
    return mask


def visit_text(frame: pd.DataFrame) -> pd.Series:
    """How each series' visit is described: its study description, else its session label.

    DICOM studies carry a StudyDescription (``Preop``); BIDS and NIfTI folders do
    not, and their session label (``ses-preop``) is the only description.
    """
    study = col(frame, "study_description").astype(str)
    return study.where(study.str.strip() != "", col(frame, "session_id").astype(str))


def _patterns_text(patterns: Sequence[str]) -> str:
    return " or ".join(f"'{pattern}'" for pattern in patterns)


def _session_keys(frame: pd.DataFrame) -> pd.Series:
    """One string per subject-session, for counting and set operations."""
    return col(frame, "subject_id") + "\x1f" + col(frame, "session_id")


def _counts(series: pd.Series, limit: int = 15) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().head(limit).items()}


def _label_example(timeline: pd.DataFrame) -> str:
    """One session label that timed a session, e.g. ``week-012``."""
    labels = [
        str(label)
        for label, basis in zip(col(timeline, "session_id"), col(timeline, "_basis"), strict=True)
        if basis != "date"
    ]
    return labels[0] if labels else ""


def _label_interval_note(intervals: pd.DataFrame, n_label: int, unit: str) -> str:
    """How label-derived intervals were computed, said with every such interval."""
    n = int((col(intervals, "interval_basis") != "date").sum())
    conversion = (
        "a week counts 7 days, a month 30.44 days (365.25 / 12) and a year 365.25 days, "
        "so month and year intervals are approximate"
    )
    return (
        f" {n} of {len(intervals)} intervals ({n_label} sessions) are DERIVED FROM SESSION "
        f"LABELS such as week-012, not from calendar dates: {conversion}. Repeat scans "
        "within one label unit (week-000-1, week-000-2) are 0 apart."
        + (f" The same figures in {unit}s are in interval_in_label_unit_*." if unit else "")
    )


def _describe(values: pd.Series) -> dict[str, float | int]:
    """n, mean, median, min and max of *values* from ``pandas.Series.describe``."""
    stats = values.astype(float).describe()
    return {
        "n": int(stats["count"]),
        "mean": round(float(stats["mean"]), 1),
        "median": round(float(stats["50%"]), 1),
        "min": round(float(stats["min"]), 1),
        "max": round(float(stats["max"]), 1),
    }


@dataclass
class DatasetSummary:
    """Tables and figures describing a dataset, derived from its index.

    Attributes:
        sessions: One row per subject-session (date, index, series count).
        availability: Subject x session rows, one count column per sequence;
            contrast-enhanced series are counted under ``<sequence>+contrast``.
        intervals: One row per pair of consecutive dated sessions of a subject.
        missing: One row per session lacking a required sequence (empty when no
            requirement was given).
        undated: One row per session without a usable date.
        groups: One row per value of ``group_by`` (empty without it).
        facts: Small JSON-serialisable figures for the tool result.
    """

    sessions: pd.DataFrame
    availability: pd.DataFrame
    intervals: pd.DataFrame
    missing: pd.DataFrame
    undated: pd.DataFrame
    facts: dict[str, Any] = field(default_factory=lambda: {})
    groups: pd.DataFrame = field(default_factory=pd.DataFrame)


def _date_sources_note(frame: pd.DataFrame, n_dated: int, n_sessions: int) -> str:
    placeholders = int(col(frame, "problems").str.contains("placeholder date").sum())
    reason = (
        f"{placeholders} series carry placeholder dates (year 1925 or earlier, e.g. "
        "1900-01-01), which are ignored. "
        if placeholders
        else ""
    )
    return (
        f"Only {n_dated} of {n_sessions} sessions have a usable date, so the time between "
        f"sessions cannot be determined. {reason}Dates could come from DICOM StudyDate, "
        "AcquisitionDateTime in JSON sidecars, acq_time in BIDS scans.tsv/sessions.tsv, or a "
        "date / days-since-baseline / age column in the clinical table."
    )


def _join_labels(labels: pd.Series) -> str:
    return "; ".join(sorted({str(label) for label in labels}))


def _join_present(values: pd.Series) -> str:
    return "; ".join(sorted({str(value) for value in values if str(value)}))


def _tesla(value: object) -> str:
    return "" if pd.isna(cast("float", value)) else f" {cast('float', value):g}T"


def filter_collection(frame: pd.DataFrame, collection: str | None) -> pd.DataFrame:
    """Restrict the index to one collection (branch of the dataset folder).

    Args:
        frame: The index from :func:`load_index`.
        collection: A collection name as listed in the summary
            (``"longitudinal/raw"``) or its leading part (``"longitudinal"``);
            None or empty keeps everything.

    Returns:
        The rows of that collection.

    Raises:
        ValueError: If the dataset has no such collection; valid names are listed.
    """
    if not collection or not collection.strip():
        return frame
    wanted = collection.strip().strip("/").lower()
    names = sorted({str(name) for name in col(frame, "collection") if str(name)})
    matching = [name for name in names if name.lower() == wanted] or [
        name for name in names if name.lower().startswith(wanted + "/")
    ]
    if not matching:
        raise ValueError(
            f"no collection {collection!r} in this index. "
            + (
                f"Valid collections: {', '.join(names)}."
                if names
                else "This dataset is a single collection; omit the collection argument."
            )
        )
    return rows(frame, col(frame, "collection").isin(matching))


def markdown_table(frame: pd.DataFrame, max_rows: int) -> str:
    """Render the first *max_rows* rows as a compact markdown table."""
    shown = frame.head(max_rows)
    header = "| " + " | ".join(str(name) for name in shown.columns) + " |"
    rule = "|" + "---|" * len(shown.columns)
    lines = [header, rule]
    for record in shown.itertuples(index=False):
        cells = ("" if pd.isna(value) else str(value) for value in record)
        lines.append("| " + " | ".join(cells) + " |")
    if len(frame) > max_rows:
        lines.append(f"({len(frame) - max_rows} more rows in the CSV file)")
    return "\n".join(lines)


def load_tables(index_path: str | Path) -> pd.DataFrame | None:
    """Read the table inventory written next to the index, if there is one."""
    path = resolve_index_path(index_path).with_name(TABLES_FILENAME)
    if not path.is_file():
        return None
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _has_more_than_age(names: object) -> bool:
    return any(not is_plain_age(name) for name in str(names).split("; ") if name)


def _tables_hint(tables: pd.DataFrame | None, collection: str | None) -> tuple[str, list[str]]:
    """Name the tables in the folder that may hold dates or intervals."""
    if tables is None or tables.empty:
        return "", []
    useful = rows(tables, (col(tables, "date_columns") != "") | (col(tables, "time_columns") != ""))
    if collection:
        branch = collection.strip("/").split("/")[0].lower()
        near = rows(useful, col(useful, "path").str.lower().str.startswith(branch + "/"))
        useful = near if len(near) else useful
    if useful.empty:
        return "", []
    # A table whose only time-like column is an age says little about visit dates.
    beyond_age = (col(useful, "date_columns") != "") | col(useful, "time_columns").map(
        _has_more_than_age
    )
    if bool(beyond_age.any()):
        useful = rows(useful, beyond_age)
    parts: list[str] = []
    for record in useful.head(_MAX_HINT_TABLES).to_dict("records"):
        names = [n for n in f"{record['date_columns']}; {record['time_columns']}".split("; ") if n]
        parts.append(f"{record['path']} (columns: {', '.join(names[:8])})")
    more = (
        f" and {len(useful) - _MAX_HINT_TABLES} more in tables.csv"
        if len(useful) > _MAX_HINT_TABLES
        else ""
    )
    hint = (
        f"These tables in the folder may hold dates or intervals: {'; '.join(parts)}{more}. "
        "Use medmcp-stats describe_table on that column (compare_groups or describe_table "
        "with where=... to split patients and controls), or ask the user which column holds "
        "the visit dates. Nothing was computed from these tables."
    )
    return hint, [str(path) for path in useful["path"]]


_NO_VALUE = "(none)"


def _joined_values(values: pd.Series) -> str:
    """``Intraop + Preop``: the distinct values of one subject, sorted."""
    return " + ".join(sorted({str(value) for value in values}))


def group_counts(frame: pd.DataFrame, group_by: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Subjects, sessions and series per value of *group_by*, and value combinations.

    Every series counts, masks and localizers included. Values are compared as
    written (``Preop`` and ``PREOP`` are two values); an empty value is
    ``(none)``.

    Args:
        frame: The index (already restricted to a collection, if any).
        group_by: ``"study_description"`` or ``"session_id"``.

    Returns:
        ``(groups, combinations)``: ``groups`` has one row per value with
        ``n_subjects``, ``n_sessions`` and ``n_series``; ``combinations`` has one
        row per set of values a subject has (``"Intraop + Preop"``) with
        ``n_subjects``, most common first.
    """
    values = col(frame, group_by).astype(str).str.strip().replace("", _NO_VALUE)
    work = pd.DataFrame(
        {
            "value": values,
            "subject_id": col(frame, "subject_id").astype(str),
            "session": _session_keys(frame),
        }
    )
    groups = (
        work.groupby("value", sort=True)
        .agg(
            n_subjects=("subject_id", "nunique"),
            n_sessions=("session", "nunique"),
            n_series=("session", "size"),
        )
        .reset_index()
        .rename(columns={"value": group_by})
        .sort_values(["n_subjects", group_by], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )
    per_subject = work.groupby("subject_id")["value"].agg(_joined_values)
    combinations = (
        per_subject.value_counts().rename_axis("values").reset_index(name="n_subjects")
        if len(per_subject)
        else pd.DataFrame(columns=pd.Index(["values", "n_subjects"]))
    )
    return groups, combinations


def summarize_index(
    frame: pd.DataFrame,
    require: Sequence[str | Sequence[str]] = (),
    *,
    tables: pd.DataFrame | None = None,
    collection: str | None = None,
    group_by: str | None = None,
) -> DatasetSummary:
    """Describe a dataset from its series index.

    Args:
        frame: The index from :func:`load_index`.
        require: Sequences every session should hold, e.g.
            ``["FLAIR", "T1+contrast"]``; an inner list holds alternatives
            (``[["T2", "STIR"], "T1"]``: T2 or STIR, and T1).
        tables: The table inventory from :func:`load_tables`, used to point at
            clinical tables when the images carry no dates.
        collection: Restrict the summary to one collection of the folder.
        group_by: ``"study_description"`` or ``"session_id"``: count subjects,
            sessions and series per value, and subjects per combination of
            values (``Intraop + Preop``); see :func:`group_counts`.

    Returns:
        A :class:`DatasetSummary` with the tables and the summary figures.

    Raises:
        ValueError: If a requirement names an unknown sequence or ``group_by``
            an unknown field.
    """
    requirements, reread = resolve_bare_contrast(
        [parse_requirement_group(item) for item in require]
    )
    if group_by is not None and group_by not in GROUP_BY_FIELDS:
        raise ValueError(
            f"invalid group_by {group_by!r}. Valid values: {', '.join(GROUP_BY_FIELDS)}."
        )
    all_collections = collection_breakdown(frame)
    frame = filter_collection(frame, collection)
    assigned = rows(frame, col(frame, "session_id") != "").copy()
    enhanced = col(assigned, "contrast") == "yes"
    assigned["label"] = col(assigned, "sequence") + enhanced.map({True: "+contrast", False: ""})
    keys = ["subject_id", "session_id"]

    sessions = (
        assigned.groupby(keys, sort=False)
        .agg(
            session_index=("session_index", "first"),
            session_date=("session_date", "first"),
            days_since_first_session=("days_since_first_session", "first"),
            days_basis=("days_basis", "first"),
            visit_id=("visit_id", "first"),
            study_relation=("study_relation", _join_present),
            n_series=("path", "size"),
            sequences=("label", _join_labels),
        )
        .reset_index()
    )
    sessions["_subject"] = natural_rank(col(sessions, "subject_id")) if len(sessions) else []
    sessions = sessions.sort_values(["_subject", "session_index"], kind="stable").drop(
        columns="_subject"
    )

    availability = (
        pd.crosstab([assigned[key] for key in keys], col(assigned, "label")).reset_index()
        if len(assigned)
        else pd.DataFrame(columns=pd.Index(keys))
    )
    availability = sessions[[*keys, "session_index", "session_date"]].merge(
        availability, on=keys, how="left"
    )

    # Intervals between consecutive sessions of a subject, by pandas date arithmetic;
    # for subjects without dates whose session labels give a time (week-012), by the
    # day offsets the index derived from those labels.
    when = pd.to_datetime(col(sessions, "session_date"), errors="coerce")
    from_label = col(sessions, "days_basis").astype(str).str.startswith("label") & when.isna()
    timeline = sessions.assign(
        _t=(when - pd.Timestamp(0))
        .dt.days.astype(float)
        .where(~from_label, col(sessions, "days_since_first_session").astype(float)),
        _basis=col(sessions, "days_basis").astype(str).where(from_label, "date"),
    )
    previous = timeline.groupby("subject_id")[
        ["session_id", "session_index", "session_date", "_t"]
    ].shift(1)
    pairs = timeline.assign(
        from_session=col(previous, "session_id"),
        from_session_index=col(previous, "session_index"),
        from_date=col(previous, "session_date"),
        interval_days=col(timeline, "_t") - col(previous, "_t"),
        interval_basis=col(timeline, "_basis"),
    ).rename(
        columns={
            "session_id": "to_session",
            "session_index": "to_session_index",
            "session_date": "to_date",
        }
    )
    intervals = pairs.loc[
        col(pairs, "interval_days").notna(),
        [
            "subject_id",
            "from_session",
            "to_session",
            "from_session_index",
            "to_session_index",
            "from_date",
            "to_date",
            "interval_days",
            "interval_basis",
        ],
    ].reset_index(drop=True)
    intervals["interval_days"] = col(intervals, "interval_days").astype(int)
    timed = rows(timeline, col(timeline, "_t").notna())
    spans = timed.groupby("subject_id")["_t"].agg(["min", "max", "size"])
    spans = spans[spans["size"] >= 2]
    followup = spans["max"] - spans["min"]
    label_bases = sorted(set(col(intervals, "interval_basis")) - {"date"})
    label_unit = (
        label_bases[0].removeprefix("label_").removesuffix("s")
        if len(label_bases) == 1 and not (col(intervals, "interval_basis") == "date").any()
        else ""
    )
    label_unit = label_unit if label_unit in LABEL_UNIT_DAYS else ""
    intervals["from_session_index"] = col(intervals, "from_session_index").astype("Int64")

    per_subject = sessions.groupby("subject_id").size()
    n_sessions = len(sessions)
    n_dated = int((col(sessions, "session_date") != "").sum())
    facts: dict[str, Any] = {
        "n_subjects": int(col(frame, "subject_id").nunique()),
        "n_sessions": n_sessions,
        "n_visits": int(
            sessions.assign(_visit=col(sessions, "visit_id").astype(str))
            .drop_duplicates(["subject_id", "_visit"])
            .shape[0]
        ),
        "same_day_studies": same_day_studies(frame),
        "n_series": len(frame),
        "sessions_per_subject": _counts(per_subject.astype(str) + " session(s)"),
        "n_subjects_with_2plus_sessions": int((per_subject >= 2).sum()),
        "n_sessions_with_date": n_dated,
        "n_sessions_without_date": n_sessions - n_dated,
        "sequences": _counts(col(assigned, "label"), limit=30),
        "planes": _counts(col(frame, "plane")),
        "modalities": _counts(col(frame, "modality").replace("", "unknown")),
        "scanners": _counts(
            (
                col(frame, "manufacturer")
                + " "
                + col(frame, "model")
                + col(frame, "field_strength_t").map(_tesla)
            )
            .str.strip()
            .replace("", "unknown")
        ),
        "n_unknown_sequence": int((col(frame, "sequence") == "unknown").sum()),
        "n_low_confidence_sequence": int(
            (
                (col(frame, "sequence") != "unknown") & (col(frame, "sequence_confidence") == "low")
            ).sum()
        ),
        "n_unknown_plane": int((col(frame, "plane") == "unknown").sum()),
        "n_unknown_contrast": int((col(frame, "contrast") == "unknown").sum()),
        "n_series_not_in_a_session": int((col(frame, "session_id") == "").sum()),
    }
    facts.update(
        {
            "collection": collection or None,
            "collections": all_collections,
            "collections_note": (
                ""
                if not all_collections
                else f"These figures are for the collection '{collection}' only."
                if collection
                else f"This folder holds {len(all_collections)} separate collections "
                f"({', '.join(all_collections)}); the figures here are totals across them, "
                "which are rarely what is asked. Report the per-collection counts in "
                "'collections', or call again with collection=<name>."
            ),
            "interval_days_all_consecutive": None,
            "interval_days_first_to_second": None,
            "interval_days_by_session_pair": None,
            "interval_days_excluding_zero": None,
            "n_zero_intervals": None,
            "followup_days_first_to_last": None,
            "interval_basis": _counts(col(intervals, "interval_basis")),
            "interval_label_unit": label_unit or None,
            "interval_in_label_unit_all_consecutive": None,
            "interval_in_label_unit_excluding_zero": None,
            "followup_in_label_unit": None,
        }
    )
    if len(intervals):
        facts["intervals_available"] = True
        days = col(intervals, "interval_days")
        positive = cast("pd.Series", days[days > 0])
        facts["interval_days_all_consecutive"] = _describe(days)
        facts["n_zero_intervals"] = int((days == 0).sum())
        if (days > 0).any():
            facts["interval_days_excluding_zero"] = _describe(positive)
        if len(followup):
            facts["followup_days_first_to_last"] = _describe(cast("pd.Series", followup))
        if label_unit:
            factor = LABEL_UNIT_DAYS[label_unit]
            facts["interval_in_label_unit_all_consecutive"] = _describe(days / factor)
            if (days > 0).any():
                facts["interval_in_label_unit_excluding_zero"] = _describe(positive / factor)
            facts["followup_in_label_unit"] = _describe(cast("pd.Series", followup / factor))
        first_pair = rows(
            intervals,
            (col(intervals, "from_session_index") == 1) & (col(intervals, "to_session_index") == 2),
        )
        if len(first_pair):
            facts["interval_days_first_to_second"] = _describe(col(first_pair, "interval_days"))
        by_pair: dict[str, dict[str, float | int]] = {}
        pair_label = (
            "session "
            + col(intervals, "from_session_index").astype(str)
            + " -> "
            + col(intervals, "to_session_index").astype(str)
        )
        for label, values in intervals.groupby(pair_label, sort=True)["interval_days"]:
            by_pair[str(label)] = _describe(values)
        facts["interval_days_by_session_pair"] = by_pair
        n_label = int(from_label.sum())
        n_untimed = int(col(timeline, "_t").isna().sum())
        facts["interval_note"] = (
            "Intervals are between consecutive sessions of the same subject, in days."
            + (_label_interval_note(intervals, n_label, label_unit) if n_label else "")
            + (
                f" {n_untimed} of {n_sessions} sessions have no usable date"
                + (" or time in their label" if n_label else "")
                + " and are left out."
                if n_untimed
                else ""
            )
        )
    else:
        facts["intervals_available"] = False
        single = bool(n_sessions) and int(per_subject.max()) < 2
        notes = (
            ["Every subject has a single imaging session, so there are no intervals."]
            if single
            else []
        )
        if not single or n_dated < n_sessions:
            notes.append(_date_sources_note(frame, n_dated, n_sessions))
        facts["interval_note"] = " ".join(notes)

    n_label_timed = int(from_label.sum())
    undated = cast(
        "pd.DataFrame",
        rows(sessions, col(sessions, "session_date") == "")[
            ["subject_id", "session_id", "session_index", "n_series"]
        ],
    ).reset_index(drop=True)
    listed = [
        f"{subject} {session}"
        for subject, session in zip(undated["subject_id"], undated["session_id"], strict=True)
    ]
    hint, hint_tables = _tables_hint(tables, collection)
    label_sentence = (
        f" {n_label_timed} of them are timed by their session labels "
        f"(e.g. {_label_example(timeline)}), so their intervals are derived from the labels, "
        "not from dates."
        if n_label_timed
        else ""
    )
    if not len(undated):
        dates_note = f"All {n_sessions} sessions have a usable date."
    elif n_dated == 0:
        dates_note = (
            f"No dates in the image metadata ({n_sessions} sessions, none with a date)."
            + label_sentence
        )
    elif n_label_timed:
        dates_note = (
            f"{len(undated)} of {n_sessions} sessions have no date in their metadata."
            + label_sentence
        )
    else:
        shown = ", ".join(listed[:_MAX_LISTED]) + (
            f" and {len(listed) - _MAX_LISTED} more" if len(listed) > _MAX_LISTED else ""
        )
        dates_note = (
            f"{len(undated)} of {n_sessions} sessions have no date in their metadata and are "
            f"left out of the intervals: {shown}."
        )
    facts["dates"] = {
        "sessions_total": n_sessions,
        "sessions_with_date": n_dated,
        "sessions_without_date": n_sessions - n_dated,
        "subjects_total": int(col(frame, "subject_id").nunique()),
        "subjects_with_interval": int(col(intervals, "subject_id").nunique()),
        "n_intervals": len(intervals),
        "sessions_timed_by_label": n_label_timed,
        "note": " ".join(
            part for part in (dates_note, hint if len(undated) > n_label_timed else "") if part
        ),
        "tables_that_may_hold_dates": hint_tables,
    }
    if len(undated) > n_label_timed and hint:
        facts["interval_note"] = f"{facts['interval_note']} {hint}"
    for key in (
        "required",
        "n_sessions_with_all_required",
        "n_sessions_missing_required",
        "n_subjects_with_all_required_in_one_session",
        "n_subjects_without_a_complete_session",
        "sessions_with_each_required",
        "requirement_note",
    ):
        facts[key] = None

    missing_rows: list[dict[str, object]] = []
    if requirements:
        session_key = _session_keys(assigned)
        labels = [requirement_text(item) for item in requirements]
        present = {
            label: set(session_key[_requirement_mask(assigned, item)])
            for label, item in zip(labels, requirements, strict=True)
        }
        complete: set[str] = set.intersection(*present.values()) if present else set()
        table = sessions.assign(_key=_session_keys(sessions))
        for record in table.to_dict("records"):
            lacking = [label for label in labels if record["_key"] not in present[label]]
            if lacking:
                missing_rows.append(
                    {
                        "subject_id": record["subject_id"],
                        "session_id": record["session_id"],
                        "session_index": record["session_index"],
                        "missing": "; ".join(lacking),
                    }
                )
        subjects_complete = {key.split("\x1f")[0] for key in complete}
        all_subjects = set(col(sessions, "subject_id"))
        facts["required"] = labels
        facts["n_sessions_with_all_required"] = len(complete)
        facts["n_sessions_missing_required"] = len(missing_rows)
        facts["n_subjects_with_all_required_in_one_session"] = len(subjects_complete)
        facts["n_subjects_without_a_complete_session"] = len(all_subjects - subjects_complete)
        facts["sessions_with_each_required"] = {label: len(present[label]) for label in labels}
        facts["requirement_note"] = " ".join(
            [
                *(f"{note}." for note in reread),
                "'+contrast' counts only series whose contrast is 'yes'; series with unknown "
                "contrast are not counted as enhanced.",
            ]
        )
    missing = pd.DataFrame(
        missing_rows, columns=pd.Index(["subject_id", "session_id", "session_index", "missing"])
    )
    groups, combinations = (
        group_counts(frame, group_by) if group_by else (pd.DataFrame(), pd.DataFrame())
    )
    facts["group_by"] = group_by
    facts["groups"] = cast("list[dict[str, Any]]", groups.to_dict("records")) if group_by else None
    facts["group_combinations"] = (
        dict(zip(combinations["values"], combinations["n_subjects"].astype(int), strict=True))
        if group_by
        else None
    )
    return DatasetSummary(sessions, availability, intervals, missing, undated, facts, groups)


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #


@dataclass
class Selection:
    """The series that pass a set of criteria, with a step-by-step flow.

    Attributes:
        selected: The matching rows of the index.
        flow: One entry per applied criterion with the series, sessions and
            subjects left, how many it removed and how many of those were dropped
            because the value was unknown.
        dropped_unknown: Series dropped as unknown, per field.
        criteria: The validated criteria, as applied.
        n_localizers_held_back: Localizers that meet every other criterion but are
            excluded by default (0 when ``include_localizers`` is set).
        n_masks_held_back: Masks and non-image objects that meet every other
            criterion but are excluded by default.
        n_sessions_if_unknown_contrast_counted: Sessions that would satisfy
            ``require_in_session`` if unknown contrast counted as a match (None
            when not applicable).
        subjects_not_found: Ids of the ``subjects`` criterion that match no
            subject of the index, not even ignoring case and a ``sub-`` prefix.
        visit_requirements: Per ``require_in_visits`` item, its text and how many
            subjects meet it on its own (and how many do not), counted on every
            series of the collection.
        n_subjects_meeting_all_visit_requirements: Subjects meeting every item
            (each item may be met in a different visit), or None.
        questions: One per filter that removed every matching series of some
            sessions the other criteria keep (see :func:`filter_questions`):
            the user decides whether to include them.
    """

    selected: pd.DataFrame
    flow: list[dict[str, object]]
    dropped_unknown: dict[str, int]
    criteria: dict[str, Any]
    n_localizers_held_back: int
    n_masks_held_back: int
    n_sessions_if_unknown_contrast_counted: int | None
    subjects_not_found: list[str] = field(default_factory=lambda: [])
    visit_requirements: list[dict[str, object]] = field(default_factory=lambda: [])
    n_subjects_meeting_all_visit_requirements: int | None = None
    questions: list[dict[str, object]] = field(default_factory=lambda: [])


def _as_list(value: object, key: str) -> list[Any]:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(cast("Sequence[Any]", value))
    raise ValueError(f"criterion {key!r} must be a value or a list of values, got {value!r}")


def _choices(values: list[Any], key: str, valid: Sequence[str]) -> list[str]:
    by_lower = {item.lower(): item for item in valid}
    chosen: list[str] = []
    for value in values:
        match = by_lower.get(str(value).strip().lower())
        if match is None:
            raise ValueError(f"invalid {key} {value!r}. Valid values: {', '.join(valid)}.")
        chosen.append(match)
    return chosen


def _visit_item(item: object, number: int) -> dict[str, Any]:
    """Validate one ``require_in_visits`` item into its canonical form."""
    example = "{'study_description': 'preop', 'description': 'tumor seg'}"
    if not isinstance(item, Mapping):
        raise ValueError(
            f"require_in_visits item {number} must be an object such as {example}, got {item!r}"
        )
    fields = cast("Mapping[object, object]", item)
    unknown = [str(name) for name in fields if name not in VISIT_ITEM_KEYS]
    if unknown:
        raise ValueError(
            f"require_in_visits item {number} has unknown keys {unknown}. Valid keys: "
            f"{', '.join(VISIT_ITEM_KEYS)}."
        )
    clean: dict[str, Any] = {}
    for name, value in fields.items():
        if value is None:
            continue
        if name in {"description", "study_description"}:
            clean[str(name)] = parse_text_patterns(value, f"require_in_visits[{number}].{name}")
        elif name == "sequence":
            clean["sequence"] = _canonical_requirement(parse_requirement_group(value))
        else:
            clean["modality"] = [str(part).strip().upper() for part in _as_list(value, "modality")]
    if not clean:
        raise ValueError(f"require_in_visits item {number} is empty; write it like {example}")
    return clean


def visit_item_mask(frame: pd.DataFrame, item: Mapping[str, Any]) -> pd.Series:
    """Series that satisfy one ``require_in_visits`` item on their own."""
    mask = pd.Series(True, index=frame.index)
    if "description" in item:
        mask &= text_mask(col(frame, "series_description"), item["description"])
    if "study_description" in item:
        mask &= text_mask(visit_text(frame), item["study_description"])
    if "sequence" in item:
        mask &= _requirement_mask(frame, parse_requirement_group(item["sequence"]))
    if "modality" in item:
        mask &= col(frame, "modality").str.upper().isin(item["modality"])
    return mask


def visit_item_text(item: Mapping[str, Any]) -> str:
    """``a series described as 'tumor seg' in a visit described as 'preop'``."""
    text = "a"
    if "sequence" in item:
        text += " " + requirement_text(parse_requirement_group(item["sequence"]))
    text += " series"
    if "modality" in item:
        text += f" (modality {' or '.join(item['modality'])})"
    if "description" in item:
        text += f" described as {_patterns_text(item['description'])}"
    if "study_description" in item:
        text += f" in a visit described as {_patterns_text(item['study_description'])}"
    return text


def validate_criteria(criteria: Mapping[str, object]) -> dict[str, Any]:
    """Check selection criteria and normalise them; errors name the valid values.

    Args:
        criteria: The criteria as passed to ``select_series``.

    Returns:
        The criteria with list-valued fields as lists and names in canonical case.

    Raises:
        ValueError: On an unknown key or value.
    """
    unknown = [key for key in criteria if key not in CRITERIA_KEYS]
    if unknown:
        raise ValueError(f"unknown criteria {unknown}. Valid criteria: {', '.join(CRITERIA_KEYS)}.")
    clean: dict[str, Any] = {}
    for key, value in criteria.items():
        if value is None:
            continue
        if key == "sequence":
            names = [_SEQUENCE_ALIASES.get(str(v).strip().lower(), v) for v in _as_list(value, key)]
            clean[key] = _choices(names, key, SEQUENCE_LABELS)
        elif key == "plane":
            clean[key] = _choices(_as_list(value, key), key, PLANES)
        elif key == "contrast":
            clean[key] = _choices([value], key, CONTRAST_VALUES)[0]
        elif key == "modality":
            clean[key] = [str(item).strip().upper() for item in _as_list(value, key)]
        elif key in {"description", "study_description"}:
            clean[key] = parse_text_patterns(value, key)
        elif key == "require_in_visits":
            items = [value] if isinstance(value, Mapping) else _as_list(value, key)
            clean[key] = [_visit_item(item, n) for n, item in enumerate(items, 1)]
            if not clean[key]:
                raise ValueError(
                    "require_in_visits needs at least one item, e.g. "
                    "[{'study_description': 'preop', 'description': 'tumor seg'}]"
                )
        elif key == "collection":
            clean[key] = str(value).strip()
        elif key == "subjects":
            clean[key] = [str(item).strip() for item in _as_list(value, key)]
        elif key in {"run", "acq"}:
            clean[key] = [
                str(item).strip().removeprefix(f"{key}-") for item in _as_list(value, key)
            ]
        elif key == "min_b_value":
            try:
                clean[key] = float(cast("float", value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"min_b_value must be a number in s/mm², got {value!r}") from exc
        elif key == "session_index":
            clean[key] = [_session_position(item, value) for item in _as_list(value, key)]
        elif key in {"min_slice_thickness_mm", "max_slice_thickness_mm"}:
            try:
                clean[key] = float(cast("float", value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be a number in millimetres, got {value!r}") from exc
        elif key in {"is_3d", "include_localizers", "include_masks", "exclude_derived"}:
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false, got {value!r}")
            clean[key] = value
        elif key == "require_in_session":
            clean[key] = [
                _canonical_requirement(parse_requirement_group(item))
                for item in _as_list(value, key)
            ]
        elif key == "unknown_policy":
            if not isinstance(value, Mapping):
                raise ValueError(
                    "unknown_policy must map a field to 'exclude' or 'include', e.g. "
                    "{'contrast': 'include'}"
                )
            policy: dict[str, str] = {}
            for name, choice in cast("Mapping[object, object]", value).items():
                if name not in UNKNOWN_FIELDS:
                    raise ValueError(
                        f"unknown_policy has no field {name!r}. Valid fields: "
                        f"{', '.join(UNKNOWN_FIELDS)}."
                    )
                policy[str(name)] = _choices([choice], f"unknown_policy[{name}]", UNKNOWN_POLICIES)[
                    0
                ]
            clean[key] = policy
    return clean


#: Relative session positions ``session_index`` takes besides numbers.
SESSION_POSITIONS: Final = ("first", "last")


def _session_position(item: object, value: object) -> int | str:
    """One ``session_index`` item: a session number, or ``"first"`` / ``"last"``."""
    if isinstance(item, str) and item.strip().lower() in SESSION_POSITIONS:
        return item.strip().lower()
    try:
        if isinstance(item, bool):
            raise TypeError
        return int(cast("int", item))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "session_index must be session numbers (1 = first session) or 'first' / "
            f"'last' (each subject's first / last session), got {value!r}"
        ) from exc


def session_position_mask(
    current: pd.DataFrame, sessions_of: pd.DataFrame, wanted: Sequence[int | str]
) -> pd.Series:
    """Rows of *current* in the wanted sessions of their subject.

    ``"first"`` / ``"last"`` are the lowest / highest ``session_index`` of the
    subject in *sessions_of* (every series of the subject, so the subject's
    own first and last session, whatever they hold).
    """
    index = col(current, "session_index")
    numbers = [item for item in wanted if isinstance(item, int)]
    mask = index.isin(numbers).fillna(False).astype(bool)
    positions = [item for item in wanted if isinstance(item, str)]
    if positions:
        numbered = pd.DataFrame(
            {
                "subject": col(sessions_of, "subject_id").astype(str),
                "index": col(sessions_of, "session_index").astype("Float64"),
            }
        )
        grouped = numbered.groupby("subject")["index"]
        subjects = col(current, "subject_id").astype(str)
        for position in positions:
            bound = cast("pd.Series", grouped.min() if position == "first" else grouped.max())
            mapped = subjects.map(bound)
            mask |= (index.astype("Float64") == mapped).fillna(False).astype(bool)
    return mask


def session_positions(current: pd.DataFrame, sessions_of: pd.DataFrame) -> pd.Series:
    """Per row of *current*: ``first``, ``last``, ``first+last`` or ``""``.

    ``first+last`` is a subject's only session. Judged on the subject's sessions
    in *sessions_of*, as :func:`session_position_mask`.
    """
    index = col(current, "session_index")
    first = session_position_mask(current, sessions_of, ["first"]).to_numpy(dtype=bool)
    last = session_position_mask(current, sessions_of, ["last"]).to_numpy(dtype=bool)
    known = index.notna().to_numpy(dtype=bool)
    labels = [
        "+".join(name for name, hit in (("first", f), ("last", t)) if hit) if k else ""
        for f, t, k in zip(first, last, known, strict=True)
    ]
    return pd.Series(labels, index=current.index, dtype=object)


def _entity_key(label: object) -> str:
    """A BIDS entity label compared without case and leading zeros (``01`` = ``1``)."""
    text = str(label).strip().lower()
    return text.lstrip("0") or ("0" if text else "")


def _subject_key(subject: object) -> str:
    """``sub-P01`` and ``p01`` are one subject: case and a BIDS prefix ignored."""
    text = str(subject).strip().casefold()
    return text.removeprefix("sub-")


def match_subjects(subject_ids: pd.Series, wanted: Sequence[str]) -> tuple[pd.Series, list[str]]:
    """Rows whose subject is in *wanted*, and the wanted ids that match nothing.

    An id matches exactly, or else ignoring case and a leading ``sub-``, so
    ``"001"`` finds the BIDS subject ``sub-001``.
    """
    present = set(subject_ids.astype(str))
    exact = [item for item in wanted if item in present]
    loose = {_subject_key(item) for item in wanted if item not in present}
    keys = subject_ids.astype(str).map(_subject_key)
    mask = subject_ids.astype(str).isin(exact) | keys.isin(sorted(loose))
    found = set(keys[mask])
    missing = [item for item in wanted if item not in present and _subject_key(item) not in found]
    return mask, missing


#: Subject ids listed per flow step (the counts are always complete).
_MAX_REMOVED_IDS: Final = 30


@dataclass
class _Run:
    """What one pass of the selection produced."""

    selected: pd.DataFrame
    flow: list[dict[str, object]]
    dropped_unknown: dict[str, int]
    lenient_sessions: int | None
    visit_requirements: list[dict[str, object]]
    n_subjects_meeting_all: int | None
    #: Per index row the selection removed: the criterion key that removed it.
    removed_by: dict[object, str] = field(default_factory=lambda: {})


def _run_selection(frame: pd.DataFrame, criteria: dict[str, Any]) -> _Run:
    policy: dict[str, str] = criteria.get("unknown_policy", {})
    flow: list[dict[str, object]] = []
    dropped_unknown: dict[str, int] = {}
    removed_by: dict[object, str] = {}
    current = frame

    def record(name: str, kept: pd.DataFrame, unknown: int = 0, key: str = "") -> None:
        if key:
            for label in current.index.difference(kept.index):
                removed_by.setdefault(label, key)
        flow.append(
            {
                "criterion": name,
                "series_left": len(kept),
                "sessions_left": int(_session_keys(kept).nunique()),
                "subjects_left": int(col(kept, "subject_id").nunique()),
                "series_removed": len(current) - len(kept),
                "sessions_removed": int(
                    _session_keys(current).nunique() - _session_keys(kept).nunique()
                ),
                "subjects_removed": int(
                    col(current, "subject_id").nunique() - col(kept, "subject_id").nunique()
                ),
                "series_dropped_as_unknown": unknown,
                # Who this step lost, so an answer can name them, not only count them.
                "subjects_removed_ids": sorted(
                    set(col(current, "subject_id").astype(str))
                    - set(col(kept, "subject_id").astype(str)),
                    key=natural_key,
                )[:_MAX_REMOVED_IDS],
            }
        )

    def apply(
        name: str,
        field_name: str,
        match: pd.Series,
        unknown: pd.Series | None = None,
        *,
        key: str,
    ) -> None:
        nonlocal current
        if unknown is None:
            unknown = pd.Series(False, index=current.index)
        include = policy.get(field_name, "exclude") == "include"
        keep = match | unknown if include else match & ~unknown
        n_unknown = 0 if include else int(unknown.sum())
        if n_unknown:
            dropped_unknown[field_name] = dropped_unknown.get(field_name, 0) + n_unknown
        kept = rows(current, keep)
        suffix = " (unknown kept)" if include and bool(unknown.any()) else ""
        record(name + suffix, kept, n_unknown, key)
        current = kept

    record("all series in the index", current)
    if criteria.get("collection"):
        kept = filter_collection(current, criteria["collection"])
        record(f"collection {criteria['collection']}", kept, key="collection")
        current = kept
    # Visit requirements are judged on every series of a subject, masks and
    # localizers included: "a tumour segmentation on the pre-op scan" is a mask.
    base = current
    if not criteria.get("include_localizers", False):
        apply(
            "exclude localizers and calibration scans",
            "",
            ~col(current, "is_localizer"),
            key="include_localizers",
        )
    if not criteria.get("include_masks", False):
        apply(
            "exclude masks and non-image objects (segmentations, reports, screenshots)",
            "",
            col(current, "object_kind") == "image",
            key="include_masks",
        )
    if criteria.get("exclude_derived", False):
        apply(
            "exclude derived image series (reformats, maps)",
            "",
            ~col(current, "is_derived"),
            key="exclude_derived",
        )
    pool = current
    if "subjects" in criteria:
        apply(
            f"subject in list ({len(criteria['subjects'])})",
            "",
            match_subjects(col(current, "subject_id"), criteria["subjects"])[0],
            key="subjects",
        )
    if "session_index" in criteria:
        apply(
            f"session_index in {_listed(criteria['session_index'])}",
            "session_index",
            session_position_mask(current, base, criteria["session_index"]),
            col(current, "session_index").isna(),
            key="session_index",
        )
    if "run" in criteria:
        wanted_runs = {_entity_key(item) for item in criteria["run"]}
        runs = col(current, "run").astype(str)
        apply(
            f"BIDS run in {_listed(criteria['run'])}",
            "",
            runs.map(_entity_key).isin(wanted_runs) & (runs != ""),
            key="run",
        )
    if "acq" in criteria:
        wanted_acq = {_entity_key(item) for item in criteria["acq"]}
        apply(
            f"BIDS acq in {_listed(criteria['acq'])}",
            "",
            col(current, "acq").astype(str).map(_entity_key).isin(wanted_acq),
            key="acq",
        )
    if "min_b_value" in criteria:
        top_b = pd.to_numeric(col(current, "max_b_value"), errors="coerce")
        apply(
            f"a b-value of at least {criteria['min_b_value']:g} s/mm²",
            "",
            (top_b >= criteria["min_b_value"]).fillna(False),
            key="min_b_value",
        )
    if "modality" in criteria:
        apply(
            f"modality in {_listed(criteria['modality'])}",
            "modality",
            col(current, "modality").str.upper().isin(criteria["modality"]),
            col(current, "modality") == "",
            key="modality",
        )
    if "description" in criteria:
        apply(
            f"series description matches {_patterns_text(criteria['description'])}",
            "",
            text_mask(col(current, "series_description"), criteria["description"]),
            key="description",
        )
    if "study_description" in criteria:
        apply(
            f"visit (study) described as {_patterns_text(criteria['study_description'])}",
            "",
            text_mask(visit_text(current), criteria["study_description"]),
            key="study_description",
        )
    if "sequence" in criteria:
        # "unknown" asked for by name is a match, not an unknown value to drop.
        unknown_sequence = (col(current, "sequence") == "unknown") & (
            "unknown" not in criteria["sequence"]
        )
        apply(
            f"sequence in {_listed(criteria['sequence'])}",
            "sequence",
            col(current, "sequence").isin(criteria["sequence"]),
            unknown_sequence,
            key="sequence",
        )
    if "contrast" in criteria:
        apply(
            f"contrast = {criteria['contrast']}",
            "contrast",
            col(current, "contrast") == criteria["contrast"],
            col(current, "contrast") == "unknown",
            key="contrast",
        )
    if "plane" in criteria:
        apply(
            f"plane in {_listed(criteria['plane'])}",
            "plane",
            col(current, "plane").isin(criteria["plane"]),
            col(current, "plane") == "unknown",
            key="plane",
        )
    if "is_3d" in criteria:
        apply(
            f"is_3d = {criteria['is_3d']}",
            "is_3d",
            (col(current, "is_3d") == criteria["is_3d"]).fillna(False).astype(bool),
            col(current, "is_3d").isna(),
            key="is_3d",
        )
    if "min_slice_thickness_mm" in criteria or "max_slice_thickness_mm" in criteria:
        low = criteria.get("min_slice_thickness_mm", float("-inf"))
        high = criteria.get("max_slice_thickness_mm", float("inf"))
        apply(
            f"slice thickness {low:g} to {high:g} mm",
            "slice_thickness_mm",
            col(current, "slice_thickness_mm").between(low, high),
            col(current, "slice_thickness_mm").isna(),
            key="slice_thickness_mm",
        )

    lenient_sessions: int | None = None
    if criteria.get("require_in_session"):
        count_unknown = policy.get("contrast", "exclude") == "include"
        requirements, _ = resolve_bare_contrast(
            [parse_requirement_group(item) for item in criteria["require_in_session"]]
        )
        pool_keys = _session_keys(pool)

        def complete(*, lenient: bool) -> set[str]:
            sets = [
                set(pool_keys[_requirement_mask(pool, item, count_unknown=lenient)])
                for item in requirements
            ]
            return set.intersection(*sets)

        qualifying = complete(lenient=count_unknown)
        if not count_unknown:
            lenient_sessions = len(complete(lenient=True))
        kept = rows(
            current,
            _session_keys(current).isin(list(qualifying)) & (col(current, "session_id") != ""),
        )
        record(
            "session holds all of "
            + ", ".join(
                f"({requirement_text(item)})" if len(item) > 1 else requirement_text(item)
                for item in requirements
            )
            + (" (unknown contrast counted)" if count_unknown else ""),
            kept,
            key="require_in_session",
        )
        current = kept

    visit_requirements: list[dict[str, object]] = []
    n_meeting_all: int | None = None
    if criteria.get("require_in_visits"):
        subjects = col(base, "subject_id").astype(str)
        n_base = int(subjects.nunique())
        meeting: list[set[str]] = []
        for item in criteria["require_in_visits"]:
            have = set(subjects[visit_item_mask(base, item)])
            meeting.append(have)
            visit_requirements.append(
                {
                    "requirement": visit_item_text(item),
                    "n_subjects": len(have),
                    "n_subjects_without": n_base - len(have),
                }
            )
        qualifying = set.intersection(*meeting)
        n_meeting_all = len(qualifying)
        # One cumulative flow step per item, so the flow diagram shows each loss.
        cumulative: set[str] = set(subjects)
        for item, have in zip(criteria["require_in_visits"], meeting, strict=True):
            cumulative &= have
            kept = rows(current, col(current, "subject_id").astype(str).isin(sorted(cumulative)))
            record(f"subject has {visit_item_text(item)}", kept, key="require_in_visits")
            current = kept
    return _Run(
        current,
        flow,
        dropped_unknown,
        lenient_sessions,
        visit_requirements,
        n_meeting_all,
        removed_by,
    )


#: Per-series filters that can silently cost a session its only match: when one
#: removes every series of a session that all other criteria keep, the user is
#: asked. ``slice_thickness`` stands for both thickness bounds.
QUESTION_FILTERS: Final = (
    "description",
    "study_description",
    "exclude_derived",
    "plane",
    "is_3d",
    "slice_thickness",
)
#: What each criterion key is called in a question or a missing-row reason.
FILTER_NAMES: Final = {
    "description": "the series-description filter",
    "study_description": "the visit (study) description filter",
    "exclude_derived": "exclude_derived",
    "plane": "the plane filter",
    "is_3d": "the is_3d filter",
    "slice_thickness": "the slice-thickness filter",
    "slice_thickness_mm": "the slice-thickness filter",
    "include_localizers": "the localizer exclusion (include_localizers=false)",
    "include_masks": "the mask exclusion (include_masks=false)",
    "contrast": "the contrast filter",
    "sequence": "the sequence filter",
    "modality": "the modality filter",
    "session_index": "the session_index filter",
    "subjects": "the subjects filter",
    "collection": "the collection filter",
    "run": "the BIDS run filter",
    "acq": "the BIDS acq filter",
    "min_b_value": "the b-value filter",
    "require_in_session": "require_in_session",
    "require_in_visits": "require_in_visits",
}
_MAX_QUESTION_EXAMPLES: Final = 3


def _without_filter(criteria: Mapping[str, Any], name: str) -> dict[str, Any] | None:
    """*criteria* without the filter *name*, or None when it is not applied."""
    keys = (
        ("min_slice_thickness_mm", "max_slice_thickness_mm")
        if name == "slice_thickness"
        else (name,)
    )
    if not any(criteria.get(key) not in (None, False) for key in keys):
        return None
    return {key: value for key, value in criteria.items() if key not in keys}


def _example_name(record: Mapping[str, object], *, with_geometry: bool) -> str:
    name = str(record.get("series_description", "") or "").strip()
    text = f"'{name}'" if name else Path(str(record.get("path", ""))).name
    if with_geometry:
        plane = str(record.get("plane", "") or "plane ?")
        dimension = "3D" if str(record.get("is_3d", "")).lower() in {"true", "1"} else "2D"
        text += f" ({plane}, {dimension})"
    return text


def _filter_question(
    name: str, criteria: Mapping[str, Any], n_lost: int, examples: str
) -> tuple[str, list[str]]:
    """The question and its options for sessions that filter *name* alone removed."""
    sessions = f"{n_lost} session{'s' if n_lost != 1 else ''}"
    leave = "leave them out (keep this selection; they appear as missing in the review)"
    if name in ("description", "study_description"):
        what = "series description" if name == "description" else "visit (study) description"
        patterns = _patterns_text(criteria[name])
        return (
            f"{sessions} have a series that meets every other criterion, but its {what} "
            f"does not contain {patterns} (e.g. {examples}), so {FILTER_NAMES[name]} removed "
            "them. Include them?",
            [
                f"include them: select_series again with these texts added to {name} "
                f"(or without {name})",
                leave,
            ],
        )
    if name == "exclude_derived":
        return (
            f"{sessions} have only derived series (reformats / processed images) that meet "
            f"every other criterion (e.g. {examples}); exclude_derived removed them. Use "
            "the reformat for these sessions?",
            [
                "include them: select_series again without exclude_derived; review_selection "
                "then prefers an original series wherever one exists and flags these sessions "
                "as only_derived",
                leave,
            ],
        )
    if name == "plane":
        return (
            f"{sessions} have a matching series only in another plane than "
            f"{_listed(criteria['plane'])} (e.g. {examples}). Include them?",
            [
                "include them: select_series again without plane and give the plane in the "
                "review role instead (e.g. 'T2@axial'): a 3D series in another plane is "
                "then offered for reslicing",
                leave,
            ],
        )
    label = FILTER_NAMES[name]
    return (
        f"{sessions} have a matching series that {label} alone removed (e.g. {examples}). "
        "Include them?",
        [f"include them: select_series again without {label}", leave],
    )


def filter_questions(
    frame: pd.DataFrame, criteria: Mapping[str, Any], selected: pd.DataFrame
) -> list[dict[str, object]]:
    """Questions for sessions that one filter alone left without any match.

    For each per-series filter of :data:`QUESTION_FILTERS` in *criteria*, the
    selection is run again without it; the sessions that then have a series and
    now have none were removed by that filter alone (e.g. ``description:
    ['tof']`` removing a session whose only angiogram is described 'MRV ...').
    The tool cannot know whether the filter meant to exclude them, so the user
    is asked. A filter that removes at least as many sessions as it keeps is a
    deliberate restriction ("pre-op only") and asks nothing.

    Returns:
        One question per such filter: ``filter``, ``question``, ``options``,
        ``n_sessions``, ``sessions`` (``"<subject> <session>"``, truncated) and
        ``examples`` (the removed series).
    """
    kept = set(_session_keys(selected))
    questions: list[dict[str, object]] = []
    for name in QUESTION_FILTERS:
        relaxed = _without_filter(criteria, name)
        if relaxed is None:
            continue
        alternative = _run_selection(frame, relaxed).selected
        keys = _session_keys(alternative)
        lost_rows = rows(alternative, ~keys.isin(list(kept)))
        lost = sorted(set(_session_keys(lost_rows)), key=natural_key)
        if not lost or (kept and len(lost) >= len(kept)):
            continue
        records = cast("list[dict[str, object]]", lost_rows.to_dict("records"))
        examples = list(
            dict.fromkeys(
                _example_name(record, with_geometry=name in ("plane", "is_3d"))
                for record in records
            )
        )
        question, options = _filter_question(
            name, criteria, len(lost), ", ".join(examples[:_MAX_QUESTION_EXAMPLES])
        )
        questions.append(
            {
                "filter": name,
                "question": question,
                "options": options,
                "n_sessions": len(lost),
                "sessions": [key.replace("\x1f", " ") for key in lost[:_MAX_REMOVED_IDS]],
                "examples": examples[:_MAX_LISTED],
            }
        )
    return questions


def removal_reasons(frame: pd.DataFrame, criteria: Mapping[str, Any]) -> dict[object, str]:
    """For each row of *frame* the selection removes: the criterion key that removed it.

    Args:
        frame: Index rows (any subset of the index, row labels kept).
        criteria: The selection criteria as applied (validated or raw).

    Returns:
        ``{row label: criterion key}`` (``"exclude_derived"``, ``"description"``,
        ``"include_localizers"`` ...), for removed rows only.
    """
    return _run_selection(frame, validate_criteria(criteria)).removed_by


def select_from_index(frame: pd.DataFrame, criteria: Mapping[str, object]) -> Selection:
    """Filter the series index by structured criteria and report each step.

    Localizers and non-image objects (masks, reports, screenshots) are excluded
    first unless the criteria say otherwise; derived image series such as
    reformats stay in unless ``exclude_derived`` is set. ``description`` and
    ``study_description`` match the series and visit descriptions as text.
    ``require_in_visits`` keeps subjects that have, for every item, one series
    matching it (in any visit; different items may be met in different visits),
    judged on all series of the subject including masks. ``require_in_session``
    is judged on every eligible series of a session (after those exclusions), not
    only on the series that pass the
    per-series conditions, so "T1 with contrast, in sessions that also have a
    FLAIR" works.

    Args:
        frame: The index from :func:`load_index`.
        criteria: Conditions; see :data:`CRITERIA_KEYS`.

    Returns:
        A :class:`Selection`.

    Raises:
        ValueError: On an invalid criterion; the message names valid values.
    """
    clean = validate_criteria(criteria)
    run = _run_selection(frame, clean)
    selected = run.selected
    positions = [item for item in clean.get("session_index", []) if isinstance(item, str)]
    if positions:
        scope = filter_collection(frame, clean["collection"]) if clean.get("collection") else frame
        selected = selected.assign(session_position=session_positions(selected, scope))
    with_localizers = len(_run_selection(frame, {**clean, "include_localizers": True}).selected)
    with_masks = len(_run_selection(frame, {**clean, "include_masks": True}).selected)
    not_found = (
        match_subjects(col(frame, "subject_id"), clean["subjects"])[1]
        if ("subjects" in clean)
        else []
    )
    return Selection(
        selected,
        run.flow,
        run.dropped_unknown,
        clean,
        n_localizers_held_back=with_localizers - len(selected),
        n_masks_held_back=with_masks - len(selected),
        n_sessions_if_unknown_contrast_counted=run.lenient_sessions,
        subjects_not_found=not_found,
        visit_requirements=run.visit_requirements,
        n_subjects_meeting_all_visit_requirements=run.n_subjects_meeting_all,
        questions=filter_questions(frame, clean, selected),
    )


#: Index columns ``query_index`` filters and groups by. Text columns match as a
#: case-insensitive substring or ``re:`` pattern; the others match exactly.
QUERY_TEXT_FIELDS: Final = (
    "series_description",
    "study_description",
    "path",
    "image_type",
    "kernel",
    "bids_entities",
)
QUERY_FIELDS: Final = (
    "collection",
    "subject_id",
    "session_id",
    "session_date",
    "session_index",
    "days_since_first_session",
    "study_uid",
    "series_uid",
    "series_number",
    "acquisition_time",
    "modality",
    "body_part",
    "sequence",
    "contrast",
    "plane",
    "is_3d",
    "is_derived",
    "is_localizer",
    "object_kind",
    "input_kind",
    "manufacturer",
    "model",
    "field_strength_t",
    "sex",
    "visit_id",
    "study_relation",
    "related_study_uid",
    "sequence_confidence",
    "extent_mm",
    "z_coverage_share",
    "x_min_mm",
    "x_max_mm",
    "laterality",
    "laterality_conflict",
    "b_values",
    "n_b_values",
    "max_b_value",
    "images_per_position",
    "diffusion_role",
    "run",
    "acq",
    "ses",
    *QUERY_TEXT_FIELDS,
)


@dataclass
class IndexQuery:
    """Counts of series, sessions and subjects matching a filter, per group."""

    n_series: int
    n_sessions: int
    n_subjects: int
    groups: pd.DataFrame
    where: dict[str, list[str]]
    group_by: list[str]
    #: The matching index rows.
    matched: pd.DataFrame | None = None


#: Names a model reaches for that the index calls differently.
QUERY_FIELD_ALIASES: Final = {
    "acquisition_date": "session_date",
    "study_date": "session_date",
    "series_date": "session_date",
    "scan_date": "session_date",
    "date": "session_date",
    "series_time": "acquisition_time",
    "study_time": "acquisition_time",
    "series_description_text": "series_description",
    "description": "series_description",
    "subject": "subject_id",
    "session": "session_id",
}

#: Said with an unknown field: query_index counts, it does not pick.
_PER_SESSION_HINT: Final = (
    "query_index only counts index rows. To choose which series to use per session or "
    "visit ('one T2 per session', 'which DWI for each session', 'who has A pre-op and B "
    "intra-op'), call select_series (with require_in_session / require_in_visits as "
    "needed) and then review_selection(manifest_path=<selection_path>, roles=[...]) "
    "instead of more query_index calls."
)


def _query_field(name: object, what: str) -> str:
    field_name = str(name).strip()
    field_name = QUERY_FIELD_ALIASES.get(field_name.lower(), field_name)
    if field_name not in QUERY_FIELDS:
        raise ValueError(
            f"unknown {what} field {field_name!r}. Valid: {', '.join(QUERY_FIELDS)}. "
            + _PER_SESSION_HINT
        )
    return field_name


def query_index(
    frame: pd.DataFrame,
    where: Mapping[str, object] | None = None,
    group_by: Sequence[str] | None = None,
) -> IndexQuery:
    """Count series, sessions and subjects of the index that match *where*, per group.

    Answers counting questions over the index columns without a script: "how many
    series called 'tumor seg' per study description", "subjects per scanner
    model", "sessions with a sagittal STIR". Counts come from pandas
    ``groupby`` / ``nunique``; nothing else is computed.

    Args:
        frame: The index from :func:`load_index`.
        where: ``{field: value or [values]}``; several values are alternatives,
            several fields must all hold. ``series_description``,
            ``study_description``, ``path`` and ``image_type`` match as a
            case-insensitive substring or ``re:<regex>``; other fields match the
            value exactly, ignoring case (``"True"`` / ``"False"`` for flags).
        group_by: Up to four fields to count per combination of values.

    Returns:
        An :class:`IndexQuery`.

    Raises:
        ValueError: On an unknown field, an empty value list or more than three
            group fields.
    """
    clean: dict[str, list[str]] = {}
    mask = pd.Series(True, index=frame.index)
    for key, value in (where or {}).items():
        field_name = _query_field(key, "where")
        if field_name in QUERY_TEXT_FIELDS:
            patterns = parse_text_patterns(value, field_name)
            mask &= text_mask(col(frame, field_name).astype(str), patterns)
            clean[field_name] = patterns
            continue
        wanted = [str(item).strip() for item in _as_list(value, field_name) if str(item).strip()]
        if not wanted:
            raise ValueError(f"where[{field_name!r}] needs at least one value")
        values = col(frame, field_name).astype(str).str.strip().str.lower()
        if field_name in {"run", "ses"}:
            # BIDS labels: run-1 is run-01, and a "run-" prefix is allowed.
            keys = {_entity_key(item.removeprefix(f"{field_name}-")) for item in wanted}
            mask &= values.map(_entity_key).isin(keys) & (values != "")
        else:
            mask &= values.isin([item.lower() for item in wanted])
        clean[field_name] = wanted
    groups = [_query_field(name, "group_by") for name in (group_by or [])]
    if len(groups) > 4:
        raise ValueError(
            f"group_by takes at most four fields, got {len(groups)}: {', '.join(groups)}. "
            + _PER_SESSION_HINT
        )
    hits = rows(frame, mask).copy()
    hits["_session"] = _session_keys(hits)
    if groups:
        keyed = hits.assign(**{name: col(hits, name).astype(str) for name in groups})
        table = (
            keyed.groupby(groups, dropna=False)
            .agg(
                n_series=("path", "size"),
                n_sessions=("_session", "nunique"),
                n_subjects=("subject_id", "nunique"),
            )
            .reset_index()
            .sort_values(["n_subjects", "n_series"], ascending=False, kind="stable")
            .reset_index(drop=True)
        )
    else:
        table = pd.DataFrame(columns=pd.Index(["n_series", "n_sessions", "n_subjects"]))
    return IndexQuery(
        n_series=len(hits),
        n_sessions=int(hits["_session"].nunique()),
        n_subjects=int(col(hits, "subject_id").nunique()),
        groups=table,
        where=clean,
        group_by=groups,
        matched=hits.drop(columns="_session"),
    )
