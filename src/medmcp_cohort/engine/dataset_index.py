"""Build the series index of a dataset folder: one row per series.

Walks a folder holding DICOM, NIfTI (with or without JSON sidecars), BIDS, or a
mix, reads **headers only**, and returns one table with the same columns for
every input kind. Subject, session and its date, sequence, contrast, plane,
geometry and scanner are derived deterministically; every derived label carries
an evidence string, and what cannot be derived stays ``unknown`` or empty.

Nothing here loads pixel data: DICOM files are read with their PixelData
deferred (only its offset and length are seen, which tells a file cut short),
and NIfTI files through their header plus the file size or gzip trailer. A file
that cannot be read becomes a recorded problem, never an exception. What only a
full read finds (a bad gzip CRC, NaN voxels) is left to the opt-in deep check of
``check_dataset`` (:mod:`medmcp_cohort.engine.deep_check`).
"""

from __future__ import annotations

import csv
import glob
import gzip
import json
import os
import re
import sys
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Final, cast

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from nibabel.openers import ImageOpener
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue

from medmcp_cohort.engine.derivatives import derived_names
from medmcp_cohort.engine.geometry import PlaneResult, plane_from_affine, plane_from_iop
from medmcp_cohort.engine.index_freshness import engine_id, index_fingerprint
from medmcp_cohort.engine.laterality import assign_laterality, header_side
from medmcp_cohort.engine.layout import ANNOTATION_DIR, MASK_CONTAINER, Layout, read_layout
from medmcp_cohort.engine.series_rules import (
    MR_LABELS,
    AcquisitionParams,
    SequenceLabel,
    classify_contrast,
    classify_sequence,
    normalise,
)
from medmcp_cohort.engine.table_inventory import (
    KEY_VALUE_SUFFIXES,
    MAX_TABLES,
    TableInfo,
    collect_key_values,
    describe_json_records,
    describe_key_values,
    describe_visit_table,
    inventory_tables,
    is_bids_visit_table,
    is_inventory_candidate,
    json_table_csv_name,
    key_value_csv_name,
    read_json_records,
)
from medmcp_cohort.engine.volume_header import (
    is_volume_file,
    read_volume_header,
    strip_volume_suffix,
)

#: Columns of ``series_index.csv``, in order. Other tools rely on these names.
INDEX_COLUMNS: Final[tuple[str, ...]] = (
    "dataset",
    "collection",
    "subject_id",
    "session_id",
    "session_date",
    "session_index",
    "days_since_first_session",
    "days_basis",
    "visit_id",
    "study_relation",
    "related_study_uid",
    "study_uid",
    "study_description",
    "series_uid",
    "series_number",
    "acquisition_time",
    "path",
    "input_kind",
    "modality",
    "body_part",
    "series_description",
    "sequence",
    "sequence_evidence",
    "sequence_confidence",
    "contrast",
    "contrast_evidence",
    "plane",
    "plane_evidence",
    "obliquity_deg",
    "is_3d",
    "voxel_x_mm",
    "voxel_y_mm",
    "voxel_z_mm",
    "slice_thickness_mm",
    "n_slices",
    "n_frames",
    "tr_ms",
    "te_ms",
    "ti_ms",
    "image_type",
    "is_localizer",
    "is_derived",
    "object_kind",
    "manufacturer",
    "model",
    "field_strength_t",
    "age_at_scan",
    "sex",
    # Raw header fields kept for check_dataset, so it never re-reads the files.
    "bids_suffix",
    "name_text",
    "protocol_name",
    "scanning_sequence",
    "contrast_agent",
    "header_patient_id",
    "matrix",
    "plane_nearest",
    "n_orientations",
    "instance_gaps",
    "slice_spacing_spread_mm",
    "center_mm",
    "extent_mm",
    "z_min_mm",
    "z_max_mm",
    "z_coverage_share",
    "x_min_mm",
    "x_max_mm",
    "laterality",
    "laterality_evidence",
    "laterality_conflict",
    "kernel",
    "b_values",
    "n_b_values",
    "max_b_value",
    "images_per_position",
    "diffusion_role",
    "run",
    "acq",
    "ses",
    "bids_entities",
    "header_issues",
    "problems",
)

#: Columns added in schema 8: the visit (date) grouping beside the exam
#: (``session_id``), how same-day studies relate, coverage, CT kernel, diffusion
#: b-values and the BIDS entities.
NEW_IN_SCHEMA_8: Final[tuple[str, ...]] = (
    "visit_id",
    "study_relation",
    "related_study_uid",
    "z_min_mm",
    "z_max_mm",
    "z_coverage_share",
    "kernel",
    "b_values",
    "n_b_values",
    "max_b_value",
    "images_per_position",
    "diffusion_role",
    "run",
    "acq",
    "ses",
    "bids_entities",
)

#: Columns added in schema 9: the patient-x extent and the side of the body.
NEW_IN_SCHEMA_9: Final[tuple[str, ...]] = (
    "x_min_mm",
    "x_max_mm",
    "laterality",
    "laterality_evidence",
    "laterality_conflict",
)

#: Columns added after schema 3; an older index without them still loads (empty).
OPTIONAL_COLUMNS: Final[tuple[str, ...]] = (
    "acquisition_time",
    "extent_mm",
    "study_description",
    "n_frames",
    "days_basis",
    *NEW_IN_SCHEMA_8,
    *NEW_IN_SCHEMA_9,
)

#: Version of the index layout; bump when columns or their meaning change.
INDEX_SCHEMA_VERSION: Final = 9
#: Folder inside a dataset that holds the index and the tables derived from it.
INDEX_DIRNAME: Final = ".medmcp"
INDEX_FILENAME: Final = "series_index.csv"
TABLES_FILENAME: Final = "tables.csv"
#: Tables listed in the summary JSON; ``tables.csv`` holds all described ones.
MAX_SUMMARY_TABLES: Final = 8
SUMMARY_FILENAME: Final = "dataset_summary.json"

#: Values de-identification tools write instead of a date. They are never a
#: visit date, wherever they appear.
PLACEHOLDER_DATES: Final = frozenset(
    {date(1900, 1, 1), date(1899, 12, 30), date(1, 1, 1), date(1970, 1, 1)}
)
#: Dates up to this year are kept only as part of a shifted timeline (see
#: :func:`_resolve_early_dates`); a lone one is treated as a placeholder.
_EARLY_YEAR: Final = 1925
#: A dataset whose dates all lie at or before this year is shifted as a whole.
_SHIFTED_DATASET_YEAR: Final = 1930
#: A shifted timeline of one subject spans at most this many years.
_MAX_TIMELINE_YEARS: Final = 30
_DICOM_SUFFIXES: Final = frozenset({".dcm", ".ima", ".dicom", ".dic"})
_BIDS_DATATYPES: Final = frozenset(
    {"anat", "func", "dwi", "fmap", "perf", "pet", "meg", "eeg", "ieeg", "beh", "micr", "nirs"}
)
_MR_DATATYPES: Final = frozenset({"anat", "func", "dwi", "fmap", "perf"})
_DERIVED_DIRS: Final = frozenset({"derivatives", "derivative", "derived"})
_DERIVED_ENTITIES: Final = frozenset({"desc", "space", "label", "res", "den", "from", "to"})
_DERIVED_IMAGE_TYPES: Final = frozenset(
    {
        "MPR",
        "REFORMATTED",
        "MIP",
        "MNIP",
        "MINIP",
        "SUB",
        "SUBTRACT",
        "SUBTRACTION",
        "PROJECTION IMAGE",
    }
)
#: Description words that mark a reformat or a processed copy whatever ImageType
#: says (``COR T1 MPR`` is ORIGINAL\PRIMARY on Philips; UPenn-GBM's CaPTk copies).
_DERIVED_NAME = re.compile(r"(?<![a-z])(?:mpr|mip|reformat\w*|processed_captk)(?![a-z])", re.I)
#: Slice spacing may vary by at most this much (mm) in an MPR-typed acquisition.
_MPR_SPACING_SPREAD_MM: Final = 0.1


def mpr_is_acquisition(image_type: Sequence[str], description: str, *, regular: bool) -> bool:
    r"""Whether an ``MPR`` ImageType marks an acquisition rather than a reformat.

    Siemens writes ``ORIGINAL\PRIMARY\MPR`` on 3D sequences reconstructed in
    their acquisition plane (ReMIND: every MR series), which are acquisitions.
    A real reformat is ``DERIVED\SECONDARY\MPR``, or names itself in the
    description (vs-bids ``MPR cor``, ``Reformatted``), or has irregular slices.

    Args:
        image_type: The ImageType values.
        description: SeriesDescription (or the file name for NIfTI without one).
        regular: True when the slices form one orientation, evenly spaced,
            without missing instances.

    Returns:
        True for ``ORIGINAL\PRIMARY\MPR`` with no other derived ImageType value,
        no reformat word in the description and regular slice geometry.
    """
    kinds = {part.strip().upper() for part in image_type}
    return (
        tuple(part.strip().upper() for part in image_type[:2]) == ("ORIGINAL", "PRIMARY")
        and "MPR" in kinds
        and not kinds & (_DERIVED_IMAGE_TYPES - {"MPR"})
        and _DERIVED_NAME.search(description) is None
        and regular
    )


#: A 2D MR stack with at most this many slice positions, spaced far apart, is a
#: scanogram (Hitachi ``L-Spine_SAG``: 5 slices of 5 mm, 20 mm apart, no localizer
#: word), unless it is EPI or diffusion.
_SCANOGRAM_MAX_SLICES: Final = 5
#: ... and its slices lie at least this many slice thicknesses apart.
_SCANOGRAM_GAP: Final = 2.0
_DERIVED_MODALITIES: Final = frozenset({"SEG", "RTSTRUCT", "SR", "PR", "KO"})
_MASK_MODALITIES: Final = frozenset({"SEG", "RTSTRUCT"})
_NON_IMAGE_MODALITIES: Final = frozenset(
    # M3D: 3D models (Encapsulated STL / OBJ / MTL) for printing, no pixel data.
    {"SR", "PR", "KO", "DOC", "REG", "RTPLAN", "RTDOSE", "RTRECORD", "PLAN", "AU", "ECG", "M3D"}
)
_SECONDARY_CAPTURE_UID: Final = "1.2.840.10008.5.1.4.1.1.7"
_NON_IMAGE_NAME = re.compile(
    r"dose[ _-]?(?:report|info|record|sr)|patient[ _-]?protocol|exam[ _-]?summary|"
    r"screen[ _-]?(?:save|shot|capture)|phoenix ?zip ?report",
    re.IGNORECASE,
)
_NON_IMAGE_TYPES: Final = frozenset({"SCREEN SAVE", "DOSE_INFO", "DOSE", "REPORT"})
#: A description naming a mask (CBIS-DDSM "ROI mask images", "lesion mask").
_MASK_NAME = re.compile(r"(?<![a-z])(?:roi ?)?masks?(?![a-z])|(?<![a-z])label ?map(?![a-z])", re.I)
#: A plane must hold at least this share of a series' instances to name the series.
_DOMINANT_PLANE_SHARE: Final = 0.9
_MISSING: Final = frozenset({"", "n/a", "na", "nan", "none", "null"})
_TIMEPOINT_DIR = re.compile(
    r"^(?:ses|session|study|visit|tp|timepoint|time|day|week|month|scan|baseline|followup|fu|bl|"
    r"t|v|m|w)[-_ ]?\d*(?:[-_]\d+)?$",
    re.IGNORECASE,
)
#: A folder named like a subject (``Patient-001``, ``sub01``, ``case_12``, ``P7``).
_SUBJECT_DIR = re.compile(
    r"^(?:sub|subj|subject|patient|pat|pt|participant|case|p)[-_ ]?\d+[A-Za-z0-9]*$",
    re.IGNORECASE,
)
#: Optional word before a date in a folder or session label (``ses-2021-01-15``).
_DATE_PREFIX = r"(?:(?:ses|session|visit|scan|date|study|exam)[-_ ]?)?"
#: What may follow the date: nothing, or a separator before free text or a time
#: (``2021-01-15 MRT Kopf``, ``20210115_143000``, ``2021-01-15T14:30:00``).
_DATE_TAIL = r"(?=$|[ _T-])"
#: Shapes of a calendar date in a label, year-month-day or day-month-year. The
#: separator must be the same twice (``2021-01_15`` is not a date).
_LABEL_DATE_SHAPES: Final = (
    re.compile(
        _DATE_PREFIX + r"(?P<y>\d{4})(?P<s>[-_.])(?P<m>\d{1,2})(?P=s)(?P<d>\d{1,2})" + _DATE_TAIL,
        re.IGNORECASE,
    ),
    re.compile(_DATE_PREFIX + r"(?P<y>(?:19|20)\d{2})(?P<m>\d{2})(?P<d>\d{2})" + _DATE_TAIL, re.I),
    re.compile(
        _DATE_PREFIX + r"(?P<d>\d{1,2})(?P<s>[-_.])(?P<m>\d{1,2})(?P=s)(?P<y>\d{4})" + _DATE_TAIL,
        re.IGNORECASE,
    ),
)
#: Years a date-shaped label may carry: anonymisers shift dates by decades, and
#: pandas timestamps end in 2262.
_LABEL_YEARS: Final = range(1800, 2262)
#: A session label holding a time offset with a unit: ``week-012``, ``week-000-2``
#: (LUMIERE: a second scan in week 0), ``day-30``, ``month-06``, ``M06``, ``12months``.
_LABEL_OFFSET = re.compile(
    r"^(?:(?:ses|session|visit|tp|timepoint)[-_ ]?)?"
    r"(?:(?P<unit>days?|weeks?|wks?|months?|mo|m|years?|yrs?)[-_ ]?(?P<n>\d{1,4})"
    r"|(?P<n2>\d{1,4})[-_ ]?(?P<unit2>days?|weeks?|wks?|months?|mo|years?|yrs?))"
    r"(?:[-_](?P<repeat>\d{1,2}))?$",
    re.IGNORECASE,
)
#: A session label naming an order without a unit: ``baseline``, ``followup1``, ``fu-2``,
#: ``pre`` / ``post`` (``preop``, ``post-treatment``), ``screening``.
_LABEL_ORDER = re.compile(
    r"^(?:(?:ses|session|visit|tp|timepoint)[-_ ]?)?"
    r"(?:(?P<baseline>baseline|bl)|(?P<screening>screening|scr)"
    r"|(?P<phase>pre|intra|peri|post)"
    r"(?:[-_ ]?(?:op|operative|surgery|surgical|treatment|therapy|tx))?"
    r"|(?:follow[-_ ]?up|fu)(?:[-_ ]?(?P<n>\d{1,3}))?)$",
    re.IGNORECASE,
)
#: Order of treatment phases among undated sessions: screening, then pre (with
#: baseline), intra, post, then the numbered follow-ups (1, 2, ...).
_PHASE_ORDER: Final[dict[str, float]] = {"pre": 0.0, "intra": 0.25, "peri": 0.25, "post": 0.5}
#: Days per unit of a session label: a week is 7 days, a month 30.44 (365.25 / 12)
#: and a year 365.25. Month and year offsets are therefore approximate.
LABEL_UNIT_DAYS: Final[dict[str, float]] = {
    "day": 1.0,
    "week": 7.0,
    "month": 30.44,
    "year": 365.25,
}
_UNIT_NAMES: Final[dict[str, str]] = {
    "d": "day",
    "w": "week",
    "wk": "week",
    "m": "month",
    "mo": "month",
    "y": "year",
    "yr": "year",
}


@dataclass(frozen=True)
class LabelTime:
    """When a session happened according to its label alone (no calendar date).

    Attributes:
        unit: ``day``, ``week``, ``month`` or ``year``; empty for an order-only
            label (``followup1``) and for ``baseline`` (time zero in any unit).
        amount: The offset in *unit* (``week-012``: 12), 0 for baseline, or
            None for an order-only label.
        order: Sort position among the subject's sessions (the follow-up number
            for order-only labels, the offset otherwise).
        repeat: The repeat number of a second scan at one offset (``week-000-2``: 2).
    """

    unit: str
    amount: float | None
    order: float
    repeat: int = 0


def session_label_time(label: str) -> LabelTime | None:
    """Read a time offset or an order from a session label without a date.

    ``week-012`` is 12 weeks, ``week-000-2`` the second scan of week 0,
    ``day-30`` 30 days, ``month-06`` / ``M06`` / ``6months`` 6 months, ``year-1``
    one year; ``baseline`` / ``bl`` is time zero and ``followup2`` / ``fu-2`` the
    second follow-up (an order, no time). ``screening`` < ``pre`` (``preop``) <
    ``intra`` < ``post`` (``post-treatment``) < ``followup1`` order sessions
    without a time. Anything else is None.

    Args:
        label: The session label or folder name.

    Returns:
        The :class:`LabelTime`, or None when the label names no time.
    """
    text = label.strip()
    match = _LABEL_OFFSET.match(text)
    if match is not None:
        raw_unit = (match.group("unit") or match.group("unit2")).lower()
        stem = raw_unit.rstrip("s")
        unit = _UNIT_NAMES.get(stem, stem)
        amount = float(match.group("n") or match.group("n2"))
        repeat = int(match.group("repeat") or 0)
        return LabelTime(unit, amount, amount * LABEL_UNIT_DAYS[unit], repeat)
    match = _LABEL_ORDER.match(text)
    if match is not None:
        if match.group("baseline"):
            return LabelTime("", 0.0, 0.0)
        if match.group("screening"):
            return LabelTime("", None, -1.0)
        if match.group("phase"):
            return LabelTime("", None, _PHASE_ORDER[match.group("phase").lower()])
        return LabelTime("", None, float(match.group("n") or 1))
    return None


#: Folder words (after :func:`_words`) that mark the output of a processing
#: pipeline below a subject or session folder: skull-stripped, registered or
#: segmented copies (LUMIERE's ``HD-GLIO-AUTO-segmentation/registered``).
_PROCESSING_DIR = re.compile(
    r"(?<![a-z0-9])(?:segmentations?|seg|registered|registration|skull ?strip(?:ped)?|"
    r"brain ?extract\w*|bet|pre ?processed|processed|atlas|transformations?|transforms?|"
    r"co ?registered|normali[sz]ed|resampled|bias ?corrected|outputs?|results?|masks?|"
    r"labels?)(?![a-z0-9])"
)
#: File-name words (after :func:`_words`) of a processed copy (``T1_r2s_bet``).
_PROCESSED_NAME = re.compile(
    r"(?<![a-z0-9])(?:bet|skull ?strip\w*|brain ?extract\w*|r2s|registered|reg|coreg\w*|"
    r"warped|resampled|mni|bias ?corr\w*|n4|brain$)(?![a-z0-9])"
)
_SESSION_IN_NAME = re.compile(
    r"(?:^|[_-])((?:study|ses|session|tp|timepoint|visit|week|day|month|fu|v)[-_]?\d+)(?=[_.-]|$)",
    re.IGNORECASE,
)
_SUBJECT_IN_NAME = re.compile(
    r"(?:^|[_-])((?:sub|subject|patient|pat|case|p)[-_]?\d+)(?=[_.-]|$)", re.IGNORECASE
)
#: Archives are never opened; a folder holding only these is reported, not indexed.
_ARCHIVE_SUFFIXES: Final = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".7z", ".rar")
_MASK_DIRS: Final = frozenset({"masks", "mask", "seg", "segmentation", "segmentations", "labels"})
_ISO_DATE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})")
_COMPACT_DATE = re.compile(r"^(\d{4})(\d{2})(\d{2})")
_GERMAN_DATE = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})")
#: Where a DICOM series' visit date is read from, first usable value wins.
#: StudyDate is the visit. AcquisitionDate / AcquisitionDateTime come next: they
#: are when the images were acquired, which is the visit for an original series.
#: SeriesDate follows because a derived series (reformat, post-processing) gets
#: the date it was created. ContentDate is last: secondary captures and some
#: post-processing exports carry only the date their content was made.
DICOM_DATE_TAGS: Final = (
    "StudyDate",
    "AcquisitionDate",
    "AcquisitionDateTime",
    "SeriesDate",
    "ContentDate",
)
#: Private b-value tags: ``{private creator: (creator tag, value tag)}``.
_B_VALUE_TAGS: Final[dict[str, tuple[int, int]]] = {
    "GEMS_PARM_01": (0x00430010, 0x00431039),
    "SIEMENS MR HEADER": (0x00190010, 0x0019100C),
    "Philips Imaging DD 001": (0x20010010, 0x20011003),
}
_FAST_TAGS: Final = [
    "SeriesInstanceUID",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "InstanceNumber",
    "SOPClassUID",
    "Modality",
    "StudyInstanceUID",
    "SeriesNumber",
    "SeriesDescription",
    "SeriesTime",
    "Rows",
    "Columns",
    "BitsAllocated",
    "SamplesPerPixel",
    "NumberOfFrames",
    "PixelData",
    "FloatPixelData",
    "DoubleFloatPixelData",
    # Per-instance visit dates: one UID over several dates is noted.
    *DICOM_DATE_TAGS,
    # Per-instance b-values: the standard tag, then GE, Siemens and Philips private
    # tags with their creators (a b0 and a b1400 image can share one series).
    "DiffusionBValue",
    *(tag for pair in _B_VALUE_TAGS.values() for tag in pair),
]
#: Values longer than this many bytes are not read, only located (PixelData).
_DEFER_BYTES: Final = 512
_PIXEL_TAGS: Final = (0x7FE00010, 0x7FE00008, 0x7FE00009)
_UNDEFINED_LENGTH: Final = 0xFFFFFFFF
#: Standard storage classes below this root hold images, except these branches:
#: structured reports and key objects, presentation states, encapsulated
#: documents, RT objects other than RT Image, raw data / registration /
#: fiducials, MR spectroscopy, waveforms, surfaces and value maps.
_IMAGE_STORAGE_ROOT: Final = "1.2.840.10008.5.1.4.1.1."
_NON_IMAGE_STORAGE: Final = tuple(
    _IMAGE_STORAGE_ROOT + branch
    for branch in (
        "88.",
        "11.",
        "104.",
        "481.2",
        "481.3",
        "481.4",
        "481.5",
        "481.6",
        "481.7",
        "481.8",
        "481.9",
        "66",
        "4.2",
        "9.",
        "67",
        "68.",
        "200.",
    )
)
#: Text attributes checked for their character set and maximum length (VR LO).
_TEXT_TAGS: Final = (
    ("SeriesDescription", 0x0008103E),
    ("StudyDescription", 0x00081030),
    ("ProtocolName", 0x00181030),
    ("InstitutionName", 0x00080080),
)
_LO_MAX: Final = 64
#: Modalities whose images must carry ImageOrientationPatient / ImagePositionPatient.
_CROSS_SECTIONAL: Final = frozenset({"MR", "CT", "PT", "NM"})
#: ``contrast_agent`` value when the ContrastBolusAgent tag exists but is empty.
EMPTY_TAG: Final = "(empty)"
# A qform and sform further apart than this (mm at the field-of-view corners)
# describe different positions of the same voxels.
_QFORM_SFORM_TOLERANCE_MM: Final = 1.0


@dataclass(frozen=True)
class Problem:
    """Something in the dataset that could not be read or does not fit.

    Attributes:
        kind: Short machine-readable category (``unreadable_dicom`` ...).
        path: The file or folder concerned.
        detail: What was wrong.
    """

    kind: str
    path: str
    detail: str


@dataclass
class IndexBuild:
    """The outcome of indexing one dataset folder.

    Attributes:
        frame: The series table with :data:`INDEX_COLUMNS`.
        problems: Dataset-level problems (unreadable files, empty folders ...).
        tables: Tabular files found in the folder (clinical tables), described
            from their header rows only.
        n_tables_found: All tabular files found, including those not described.
        newest_mtime: Newest modification time seen in the folder, as an ISO
            timestamp (UTC); lets a reader detect a stale index.
        n_files: Number of files visited.
        archives: Archive files (``.zip``, ``.tar``, ``.tar.gz`` ...) found; never
            opened, so their images are not in the index.
        key_values: Per-subject key-value metadata files (``Info.cfg``) grouped
            by the name of the CSV they are collected into, one record per file.
    """

    frame: pd.DataFrame
    problems: list[Problem]
    newest_mtime: str
    n_files: int
    tables: list[TableInfo] = field(default_factory=lambda: [])
    n_tables_found: int = 0
    archives: list[str] = field(default_factory=lambda: [])
    key_values: dict[str, list[dict[str, str]]] = field(default_factory=lambda: {})


@dataclass
class _Walk:
    archives: list[Path] = field(default_factory=lambda: [])
    tables: list[Path] = field(default_factory=lambda: [])
    key_values: list[Path] = field(default_factory=lambda: [])
    nifti: list[Path] = field(default_factory=lambda: [])
    dicom: list[Path] = field(default_factory=lambda: [])
    json_files: list[Path] = field(default_factory=lambda: [])
    tsv_files: list[Path] = field(default_factory=lambda: [])
    session_dirs: list[Path] = field(default_factory=lambda: [])
    pictures: list[Path] = field(default_factory=lambda: [])
    problems: list[Problem] = field(default_factory=lambda: [])
    derived: list[Path] = field(default_factory=lambda: [])
    newest: float = 0.0
    n_files: int = 0


def parse_date(value: object) -> tuple[date | None, str]:
    """Read a date from a DICOM, BIDS or free-text timestamp, tolerantly.

    Only the date part is used, so malformed times such as
    ``2025-09-01T13:21:0.530000`` (unpadded seconds) parse fine. The values
    de-identification tools write instead of a date (:data:`PLACEHOLDER_DATES`:
    1900-01-01, 1899-12-30, 0001-01-01, 1970-01-01) are rejected with a note.
    Other early dates are returned: anonymisers shift real dates into the 1910s,
    and whether such a date is part of a shifted timeline is decided per
    dataset (:func:`_resolve_early_dates`).

    Args:
        value: The raw value (``YYYYMMDD``, ISO date or datetime, ``DD.MM.YYYY``).

    Returns:
        ``(date, note)``: the date or None, and a note explaining a rejection
        (empty when the value was simply absent or parsed fine).
    """
    text = str(value).strip() if value is not None else ""
    if text.lower() in _MISSING:
        return None, ""
    match = _ISO_DATE.match(text) or _COMPACT_DATE.match(text)
    if match is not None:
        year, month, day = (int(part) for part in match.groups())
    else:
        match = _GERMAN_DATE.match(text)
        if match is None:
            return None, f"unreadable date '{text}'"
        day, month, year = (int(part) for part in match.groups())
    try:
        parsed = date(year, month, day)
    except ValueError:
        return None, f"unreadable date '{text}'"
    if parsed in PLACEHOLDER_DATES:
        return None, f"placeholder date {parsed.isoformat()} ignored"
    return parsed, ""


def _words(name: str) -> str:
    """Lower-case *name* with separators as spaces; glued words stay glued.

    Unlike :func:`normalise`, ``MSLesSeg`` stays one word, so a dataset named
    like that is not read as a segmentation folder.
    """
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _label_date_match(label: str) -> re.Match[str] | None:
    """The date shape *label* starts with, or None (see :data:`_LABEL_DATE_SHAPES`)."""
    text = label.strip()
    for shape in _LABEL_DATE_SHAPES:
        match = shape.match(text)
        if match is not None and int(match.group("y")) in _LABEL_YEARS:
            return match
    return None


def is_date_label(label: str) -> bool:
    """Whether a folder or session label is shaped like a calendar date.

    ``20210115``, ``2021-01-15``, ``2021_01_15``, ``2021.01.15``, ``15.01.2021``,
    each optionally after ``ses-`` / ``visit-`` / ``scan-`` / ``date-`` and
    optionally followed by free text or a time (``2021-01-15 MRT Kopf``,
    ``20210115_143000``, ``2021-01-15T14:30``). The shape is enough: a folder
    named ``2018-14-04`` is a visit folder with an invalid date, not a subject.
    """
    return _label_date_match(label) is not None


def session_label_date(label: str) -> tuple[date | None, str]:
    """Read a calendar date from a session or visit-folder label.

    Every shape of :func:`is_date_label` is read (``ses-20181104``,
    ``15.01.2021``, ``2021_01_15``, ``2021-01-15 MRT Kopf``). A label shaped like
    a date but impossible as one (``ses-20181404``: month 14) is not parsed into
    another date; it is returned as None with a note. A placeholder value
    (:data:`PLACEHOLDER_DATES`) is None with a note as well.

    Args:
        label: The session label or folder name.

    Returns:
        ``(date, note)``: the date or None, and a note when the label looks like
        a date but is not a valid one (empty otherwise).
    """
    match = _label_date_match(label)
    if match is None:
        return None, ""
    year, month, day = int(match.group("y")), int(match.group("m")), int(match.group("d"))
    try:
        parsed = date(year, month, day)
    except ValueError:
        reason = f"month {month:02d}" if not 1 <= month <= 12 else f"day {day:02d}"
        return None, (
            f"invalid date in session label '{label}' ({reason} does not exist); "
            "not used as the session date"
        )
    if parsed in PLACEHOLDER_DATES:
        return None, f"session label '{label}': placeholder date {parsed.isoformat()} ignored"
    return parsed, ""


def _is_session_dir(name: str) -> bool:
    """A folder that names a scan visit: a timepoint word (``V1``, ``week-012``) or a date."""
    return _TIMEPOINT_DIR.fullmatch(name) is not None or is_date_label(name)


def _first_date(candidates: Iterable[tuple[str, object]]) -> tuple[str, str]:
    """Return the first usable date among *candidates* as ISO text, plus a note.

    The note is empty when a date was found; otherwise it explains the first
    rejected value (placeholder or unreadable), if any.
    """
    first_note = ""
    for source, value in candidates:
        parsed, note = parse_date(value)
        if parsed is not None:
            return parsed.isoformat(), ""
        if note and not first_note:
            first_note = f"{source}: {note}"
    return "", first_note


_TIME = re.compile(r"(?:^|[T ])(\d{2}):?(\d{2}):?(\d{2})(?:[.,]\d*)?(?:[+-]\d{2}:?\d{2}|Z)?$")
_DICOM_DATETIME = re.compile(r"^\d{8}(\d{2})(\d{2})(\d{2})")


def parse_time(value: object) -> str:
    """Read a time of day as ``HH:MM:SS`` from DICOM, BIDS or ISO text.

    Accepts DICOM TM (``142530.123``) and DT (``20240101142530``) values, BIDS
    ``14:25:30.123`` and ISO datetimes (``2024-01-01T14:25:30``). Fractions and
    time zones are dropped. Returns an empty string when there is no usable time.
    """
    text = str(value).strip() if value is not None else ""
    if not text or text.lower() in _MISSING:
        return ""
    match = _DICOM_DATETIME.match(text) if text[:8].isdigit() and len(text) >= 14 else None
    if match is None:
        match = _TIME.search(text)
    if match is None:
        return ""
    hours, minutes, seconds = (int(part) for part in match.groups())
    if hours > 23 or minutes > 59 or seconds > 60:
        return ""
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _first_time(values: Iterable[object]) -> str:
    return next((parsed for parsed in map(parse_time, values) if parsed), "")


def natural_key(text: str) -> list[int | str]:
    """Sort key ordering ``ses-2`` before ``ses-10``."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def col(frame: pd.DataFrame, name: str) -> pd.Series:
    """Return one column as a Series (pandas' own typing leaves it ambiguous)."""
    return cast("pd.Series", frame[name])


def rows(frame: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Return the rows where *mask* is true, as a DataFrame."""
    return cast("pd.DataFrame", frame.loc[mask])


def natural_rank(values: pd.Series) -> pd.Series:
    """Rank the values of a string column in natural order (``ses-2`` < ``ses-10``)."""
    ranks = {
        value: rank
        for rank, value in enumerate(sorted(values.astype(str).unique(), key=natural_key))
    }
    return values.astype(str).map(ranks)


#: First bytes of a raw DICOM dataset (no preamble): an element of group 0002
#: (meta) or 0008 (identification) in little-endian order.
_RAW_DICOM_STARTS: Final = (b"\x02\x00", b"\x08\x00")


#: Extensions that are never DICOM and not worth opening to check.
_NOT_DICOM_SUFFIXES: Final = frozenset(
    {
        ".txt",
        ".md",
        ".rst",
        ".csv",
        ".xlsx",
        ".xls",
        ".py",
        ".m",
        ".r",
        ".sh",
        ".html",
        ".htm",
        ".xml",
        ".yaml",
        ".yml",
        ".toml",
        ".cfg",
        ".ini",
        ".log",
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
        ".svg",
        ".bval",
        ".bvec",
        ".mat",
        ".h5",
        ".hdf5",
        ".pkl",
        ".gitignore",
        ".gitattributes",
        ".lock",
        ".db",
        ".ds_store",
    }
)
#: gzip-compressed DICOM files (dcm_qa's Philips enhanced exports): read through gzip.
_DICOM_GZ_SUFFIXES: Final = (".dcm.gz", ".dicom.gz", ".ima.gz")
#: Storage class of a DICOMDIR / media directory (DIRFILE on Philips CDs): no image.
MEDIA_DIRECTORY_UID: Final = "1.2.840.10008.1.3.10"


def _dicom_candidate(path: Path) -> str:
    """How a file looks as DICOM: ``dicom``, ``empty``, ``other`` or ``skip``.

    ``.dcm`` / ``.ima`` / ``.dicom`` / ``.dic`` (and the same gzip-compressed,
    ``.dcm.gz``) are DICOM by name. Any other file whose extension is not
    plainly something else (text, pictures, code) is DICOM when it has the DICM
    magic at byte 128: AGFA exports ``011-0001.img``, Philips ``DIRFILE`` (a
    media directory, dropped later by its SOP class). An ``.img`` next to an
    ``.hdr`` is half of an Analyze pair, not DICOM. A file without extension
    (or with a numeric one, ``IM.0001``) is also DICOM when it starts like a raw
    dataset (no preamble); a zero-byte one is ``empty``, any other ``other``.
    """
    name = path.name.lower()
    suffix = path.suffix.lower()
    if suffix in _DICOM_SUFFIXES or name.endswith(_DICOM_GZ_SUFFIXES):
        return "dicom"
    if name == "dicomdir" or suffix in _NOT_DICOM_SUFFIXES:
        return "skip"
    if suffix == ".img" and (
        path.with_suffix(".hdr").exists() or path.with_suffix(".HDR").exists()
    ):
        return "skip"
    bare = not suffix or suffix[1:].isdigit()
    try:
        with path.open("rb") as handle:
            head = handle.read(132)
    except OSError:
        return "skip"
    if not head:
        return "empty" if bare else "skip"
    if head[128:132] == b"DICM" or (bare and head[:2] in _RAW_DICOM_STARTS):
        return "dicom"
    return "other" if bare else "skip"


#: Image formats nibabel reads from their header: suffix -> input_kind.
NIBABEL_FORMATS: Final[dict[str, str]] = {
    ".mgz": "mgh",
    ".mgh": "mgh",
    ".mnc": "minc",
    ".hdr": "analyze",
    ".par": "parrec",
    ".v": "ecat",
}
#: Image or imaging-related formats this stack does not read: suffix -> name.
_UNSUPPORTED_FORMATS: Final[dict[str, str]] = {
    ".head": "AFNI image (.HEAD/.BRIK)",
    ".mif": "MRtrix image (.mif)",
    ".mif.gz": "MRtrix image (.mif.gz)",
    ".mih": "MRtrix image header (.mih)",
    ".npy": "NumPy array (.npy)",
    ".gii": "GIFTI surface (.gii)",
    ".gii.gz": "GIFTI surface (.gii.gz)",
    ".tck": "MRtrix tractogram (.tck)",
    ".trk": "TrackVis tractogram (.trk)",
    ".fib.gz": "DSI Studio fibre file (.fib.gz)",
    ".src.gz": "DSI Studio source file (.src.gz)",
}
#: Second halves of a pair whose first half is indexed or reported.
_PAIRED_SUFFIXES: Final = (".brik", ".brik.gz", ".brik.bz2", ".rec")
#: CIFTI-2 files: NIfTI-2 containers of grayordinate (surface + volume) data.
_CIFTI = re.compile(
    r"\.(?:dtseries|dscalar|dconn|dlabel|ptseries|pscalar|pconn|plabel|dpconn|pdconn|dfan|"
    r"fiberTEMP)\.nii$",
    re.IGNORECASE,
)


def _other_image_format(path: Path) -> str:
    """The input kind of a nibabel-readable format, an unsupported format's name, or ''.

    ``paired`` marks the data half of a pair (``.BRIK``, ``.REC``) that is
    covered by its header file. An ``.hdr`` counts as Analyze only next to an
    ``.img``; an ECAT ``.v`` only with its ``MATRIX`` magic.
    """
    name = path.name.lower()
    for suffix, kind in _UNSUPPORTED_FORMATS.items():
        if name.endswith(suffix):
            return kind
    if name.endswith(_PAIRED_SUFFIXES):
        return "paired"
    suffix = path.suffix.lower()
    kind = NIBABEL_FORMATS.get(suffix, "")
    if kind == "analyze" and not (
        path.with_suffix(".img").exists() or path.with_suffix(".IMG").exists()
    ):
        return ""
    if kind == "ecat":
        try:
            with path.open("rb") as handle:
                if not handle.read(6).startswith(b"MATRIX"):
                    return ""
        except OSError:
            return ""
    return kind


#: Picture files: never indexed, but a folder of them can be a mask slice stack.
_PICTURE_SUFFIXES: Final = (".png", ".bmp", ".tif", ".tiff")
#: A folder whose name says it holds masks (CHAOS ``Ground/``) ...
_MASK_FOLDER = re.compile(r"ground|truth|gt|masks?|labels?|seg\w*|annotations?", re.IGNORECASE)
#: ... or picture names that do (``liver_GT_233.png``).
_MASK_PICTURE = re.compile(r"(?<![a-z])(?:gt|mask|label|seg)(?![a-z])", re.IGNORECASE)


def mask_slice_stacks(pictures: Sequence[Path]) -> dict[Path, int]:
    """Folders holding a mask as a stack of 2D pictures: ``{folder: n_slices}``.

    CHAOS keeps its ground truth as one PNG per slice in ``<case>/Ground/``.
    A folder of 2+ pictures counts when its name or most of its file names
    say mask (``Ground``, ``gt``, ``masks``, ``liver_GT_233.png``).
    """
    by_folder: dict[Path, list[Path]] = {}
    for path in pictures:
        by_folder.setdefault(path.parent, []).append(path)
    stacks: dict[Path, int] = {}
    for folder, files in by_folder.items():
        if len(files) < 2:
            continue
        named = sum(1 for path in files if _MASK_PICTURE.search(path.stem.replace("_", " ")))
        if _MASK_FOLDER.fullmatch(folder.name) or named * 2 > len(files):
            stacks[folder] = len(files)
    return stacks


def _folder_symlink(path: Path, folder: Path) -> Problem | None:
    """A problem for a symlink to a folder (never followed), or None for other entries."""
    try:
        if not path.is_symlink() or not path.is_dir():
            return None
        target = path.resolve()
    except (OSError, RuntimeError):
        return Problem("symlink_loop", str(path), "symlink cannot be resolved (loop); not followed")
    if target == folder or target in folder.parents:
        return Problem(
            "symlink_loop",
            str(path),
            f"folder symlink to its own parent folder {target}; not followed",
        )
    return Problem(
        "symlink_not_followed",
        str(path),
        f"folder symlink to {target}; not followed (index that folder directly if needed)",
    )


#: Folders of a BIDS dataset that do not hold its raw data: the original files
#: it was converted from, analysis code and task stimuli.
BIDS_SKIPPED_DIRS: Final[dict[str, str]] = {
    "sourcedata": "BIDS sourcedata/: the original files the dataset was converted from",
    "code": "BIDS code/: analysis or conversion code",
    "stimuli": "BIDS stimuli/: task stimuli",
}


def _glob_regex(pattern: str) -> str:
    """Translate one gitignore glob to a regex: ``*`` and ``?`` stay inside one folder."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[":
            end = pattern.find("]", i + 1)
            if end < 0:
                out.append(re.escape(char))
            else:
                body = pattern[i + 1 : end]
                out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
                i = end
        else:
            out.append(re.escape(char))
        i += 1
    return "".join(out)


@dataclass(frozen=True)
class IgnoreRules:
    """``.bidsignore`` patterns (gitignore syntax) of one BIDS dataset folder.

    Blank lines and ``#`` comments are skipped; ``!`` re-includes; a trailing
    ``/`` matches folders only; a pattern with a ``/`` elsewhere is anchored at
    the dataset folder, one without matches a name at any depth; ``*`` and
    ``?`` stay within one path component, ``**`` crosses them.
    """

    base: Path
    rules: tuple[tuple[re.Pattern[str], bool, bool], ...]

    @classmethod
    def parse(cls, base: Path, text: str) -> IgnoreRules:
        """Read the patterns of a ``.bidsignore`` file in *base*."""
        rules: list[tuple[re.Pattern[str], bool, bool]] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            negate = line.startswith("!")
            line = line.removeprefix("!")
            dir_only = line.endswith("/")
            line = line.rstrip("/")
            if not line:
                continue
            anchored = "/" in line
            body = _glob_regex(line.lstrip("/"))
            regex = f"^{body}$" if anchored else f"^(?:.*/)?{body}$"
            rules.append((re.compile(regex), negate, dir_only))
        return cls(base, tuple(rules))

    def ignores(self, path: Path, *, is_dir: bool) -> bool:
        """Whether *path* (below :attr:`base`) is matched; the last matching rule wins."""
        try:
            relative = path.relative_to(self.base).as_posix()
        except ValueError:
            return False
        ignored = False
        for regex, negate, dir_only in self.rules:
            if (is_dir or not dir_only) and regex.match(relative):
                ignored = not negate
        return ignored


def _walk(root: Path) -> _Walk:
    """Collect image, sidecar and table files under *root* (hidden folders skipped).

    In a BIDS dataset folder (one holding ``dataset_description.json``) the
    ``sourcedata/``, ``code/`` and ``stimuli/`` folders and everything its
    ``.bidsignore`` lists are not walked; each is recorded as a problem
    (``bids_folder_skipped`` / ``bidsignored``) so the summary says so.

    What MedMCP tools wrote beside their sources (masks, label maps, registered
    images, set folders ``<stem>_desc-<method>/``, their sidecars and ``_dseg.tsv``
    tables; see :mod:`medmcp_cohort.engine.derivatives`) is not indexed either;
    it is collected in :attr:`_Walk.derived`.
    """
    found = _Walk()
    unknown: list[Path] = []
    stack: list[tuple[Path, tuple[IgnoreRules, ...]]] = [(root, ())]
    while stack:
        folder, ignore = stack.pop()
        try:
            entries = sorted(os.scandir(folder), key=lambda entry: entry.name)
        except OSError as exc:
            found.problems.append(Problem("unreadable_folder", str(folder), type(exc).__name__))
            continue
        if not entries and folder != root:
            found.problems.append(Problem("empty_folder", str(folder), "folder holds no files"))
        if folder.name.lower().startswith("ses-"):
            found.session_dirs.append(folder)
        names = {entry.name for entry in entries}
        # Masks, label maps, registered images ... MedMCP tools wrote beside their
        # sources, with their sidecars and label tables: not scans, not metadata.
        # Skipped before their mtime counts, like the index's own folder.
        derived = derived_names(folder, names)
        bids_root = "dataset_description.json" in names
        if bids_root and ".bidsignore" in names:
            try:
                text = (folder / ".bidsignore").read_text(encoding="utf-8", errors="replace")
                ignore = (*ignore, IgnoreRules.parse(folder, text))
            except OSError as exc:
                found.problems.append(
                    Problem("unreadable_file", str(folder / ".bidsignore"), type(exc).__name__)
                )
        for entry in entries:
            path = Path(entry.path)
            if entry.name.startswith("."):
                # .medmcp (our own output), .git, .datalad ... are never data, and
                # their mtime must not count: writing the index would make it newer.
                continue
            if entry.name in derived:
                found.derived.append(path)
                continue
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
                if not is_dir:
                    # Files only: writing a mask into a folder changes the folder's
                    # mtime, not the data (index_freshness.folder_fingerprint).
                    found.newest = max(found.newest, entry.stat(follow_symlinks=False).st_mtime)
            except OSError:
                continue
            if not is_dir and entry.is_symlink():
                linked = _folder_symlink(path, folder)
                if linked is not None:
                    found.problems.append(linked)
                    continue
            if any(rules.ignores(path, is_dir=is_dir) for rules in ignore):
                # .bidsignore hides files from the BIDS validator; a clinical table
                # (ds005713 participants.xlsx) is still worth offering.
                table = not is_dir and is_inventory_candidate(path)
                if table:
                    found.tables.append(path)
                detail = "listed in .bidsignore; " + (
                    "offered as a table only" if table else "not indexed"
                )
                found.problems.append(Problem("bidsignored", str(path), detail))
                continue
            if is_dir:
                skipped = BIDS_SKIPPED_DIRS.get(entry.name.lower()) if bids_root else None
                if skipped is not None:
                    found.problems.append(
                        Problem("bids_folder_skipped", str(path), f"{skipped}; not indexed")
                    )
                else:
                    stack.append((path, ignore))
                continue
            found.n_files += 1
            lower = entry.name.lower()
            if is_inventory_candidate(path):
                found.tables.append(path)
            elif lower.endswith(KEY_VALUE_SUFFIXES):
                found.key_values.append(path)
            other_format = _other_image_format(path)
            readable = other_format in NIBABEL_FORMATS.values()
            if lower.endswith((".nii", ".nii.gz")) or is_volume_file(lower) or readable:
                found.nifti.append(path)
            elif other_format:
                if other_format != "paired":
                    found.problems.append(
                        Problem(
                            "unsupported_image_format",
                            str(path),
                            f"{other_format}: not read by this stack; not indexed",
                        )
                    )
            elif lower.endswith(_ARCHIVE_SUFFIXES):
                found.archives.append(path)
            elif lower.endswith(".json"):
                found.json_files.append(path)
            elif lower.endswith(".tsv"):
                found.tsv_files.append(path)
            elif lower.endswith(_PICTURE_SUFFIXES):
                found.pictures.append(path)
            else:
                kind = _dicom_candidate(path)
                if kind == "dicom":
                    found.dicom.append(path)
                elif kind == "empty":
                    found.problems.append(
                        Problem("empty_file", str(path), "zero-byte file without extension")
                    )
                elif kind == "other":
                    unknown.append(path)
    # A file without extension in or next to a DICOM series folder that is not
    # DICOM itself is worth a note; elsewhere (README, CHANGES, LICENSE) it is text.
    dicom_folders = {path.parent for path in found.dicom}
    series_parents = {folder.parent for folder in dicom_folders}
    for path in unknown:
        if path.parent in dicom_folders or path.parent.parent in series_parents:
            found.problems.append(
                Problem("unrecognised_file", str(path), "file without extension that is not DICOM")
            )
    return found


def _error_text(exc: BaseException) -> str:
    """An exception as ``Type: message`` (message cut to 160 characters)."""
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {message[:160]}" if message else type(exc).__name__


def _number(value: object) -> float | None:
    """Convert a header value to float, or None when absent or not numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _text(value: object) -> str:
    """Render a DICOM/JSON value as text; multi-valued ones are backslash-joined."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, MultiValue)):
        return "\\".join(str(item) for item in cast("Iterable[object]", value))
    return str(value).strip()


def _age_years(value: object) -> float | None:
    """Read an age in years from DICOM ``045Y``/``006M`` or a plain number.

    A zero age is a de-identification placeholder far more often than a newborn,
    so it is treated as missing.
    """
    text = _text(value).upper()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([YMWD]?)", text)
    if match is None:
        return None
    amount = float(match.group(1))
    divisor = {"": 1.0, "Y": 1.0, "M": 12.0, "W": 52.18, "D": 365.25}[match.group(2)]
    years = round(amount / divisor, 2)
    return years if years > 0 else None


def _sex(value: object) -> str:
    text = _text(value).upper()
    if text in {"M", "MALE"}:
        return "M"
    if text in {"F", "FEMALE", "W"}:
        return "F"
    return "O" if text == "O" else ""


#: Working columns of a row that are not written to the index.
_PRIVATE_COLUMNS: Final = (
    "_date",
    "_collection",
    "_patient_name",
    "_birth_date",
    "_top_dir",
    "_id_source",
    "_header_laterality",
)


def _empty_row(dataset: str) -> dict[str, object]:
    row: dict[str, object] = dict.fromkeys(INDEX_COLUMNS, "")
    row["dataset"] = dataset
    row.update(dict.fromkeys(_PRIVATE_COLUMNS, ""))
    return row


def _apply_plane(row: dict[str, object], plane: PlaneResult) -> None:
    row["plane"] = plane.plane
    row["plane_evidence"] = plane.evidence
    row["obliquity_deg"] = "" if plane.obliquity_deg is None else plane.obliquity_deg


def _round(value: float | None, digits: int = 3) -> object:
    return "" if value is None else round(value, digits)


# --------------------------------------------------------------------------- #
# DICOM
# --------------------------------------------------------------------------- #


@dataclass
class _DicomSeries:
    files: list[Path] = field(default_factory=lambda: [])
    orientations: dict[Path, tuple[float, ...]] = field(default_factory=lambda: {})
    positions: list[tuple[float, ...]] = field(default_factory=lambda: [])
    instance_numbers: list[int] = field(default_factory=lambda: [])
    #: Files read only with ``force=True`` (no preamble / DICM prefix).
    raw: set[Path] = field(default_factory=lambda: set())
    #: Files whose PixelData is cut short or missing, with the reason.
    damaged: dict[Path, str] = field(default_factory=lambda: {})
    matrices: Counter[str] = field(default_factory=lambda: Counter[str]())
    descriptions: Counter[str] = field(default_factory=lambda: Counter[str]())
    numbers: Counter[str] = field(default_factory=lambda: Counter[str]())
    times: set[str] = field(default_factory=lambda: set())
    #: The visit date of each instance (StudyDate first, as for the row).
    dates: set[str] = field(default_factory=lambda: set())
    study: str = ""
    notes: list[str] = field(default_factory=lambda: [])
    #: The b-value of each instance that records one (s/mm²).
    b_values: list[float] = field(default_factory=lambda: [])


def _floats(value: object, length: int) -> tuple[float, ...] | None:
    try:
        values = tuple(float(str(item)) for item in cast("Iterable[object]", value))
    except (TypeError, ValueError):
        return None
    return values if len(values) == length else None


def _functional(ds: pydicom.Dataset, group: str, key: str) -> object:
    """Read *key* from an enhanced multi-frame functional group (shared, then per-frame)."""
    for name in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        try:
            groups = ds.get(name)
            if not groups:
                continue
            items = groups[0].get(group)
            if items and key in items[0]:
                return items[0][key].value
        except (AttributeError, IndexError, KeyError, TypeError):
            continue
    return None


def _dicom_value(ds: pydicom.Dataset, key: str, group: str = "", group_key: str = "") -> object:
    """Read a top-level tag, falling back to an enhanced functional group."""
    value = ds.get(key)
    if value is None and group:
        value = _functional(ds, group, group_key or key)
    return value


def _frame_positions(ds: pydicom.Dataset) -> list[tuple[float, ...]]:
    """ImagePositionPatient of every frame of an enhanced multi-frame instance."""
    positions: list[tuple[float, ...]] = []
    try:
        frames = ds.get("PerFrameFunctionalGroupsSequence") or []
        for item in frames:
            planes = item.get("PlanePositionSequence")
            if planes:
                position = _floats(planes[0].get("ImagePositionPatient"), 3)
                if position is not None:
                    positions.append(position)
    except (AttributeError, IndexError, KeyError, TypeError):
        return []
    return positions


def _slice_spacing(
    series: _DicomSeries, iop: tuple[float, ...] | None
) -> tuple[float, float] | None:
    """Median and spread (max - min) of the distances between neighbouring slices."""
    if iop is None or len(series.positions) < 2:
        return None
    normal = np.cross(np.asarray(iop[:3]), np.asarray(iop[3:]))
    along = np.unique(np.round(np.asarray(series.positions) @ normal, 3))
    if along.size < 2:
        return None
    steps = np.diff(along)
    return float(np.median(steps)), float(np.ptp(steps))


def _dicom_volumes(
    series: _DicomSeries,
    image_type: Sequence[str],
    n_frames: int,
    frame_positions: Sequence[tuple[float, ...]],
) -> int | None:
    """How many times the series covers its slice positions (2+ is a time series).

    A Siemens ``MOSAIC`` file holds one whole volume; otherwise the images (files,
    or frames of an enhanced instance) are divided by the distinct slice positions.
    """
    if "MOSAIC" in {part.upper() for part in image_type}:
        return len(series.files)
    if n_frames > 1 and frame_positions:
        return n_frames // max(1, len(set(frame_positions)))
    distinct = len(set(series.positions))
    if not distinct:
        return None
    return len(series.files) // distinct


def mosaic_images(ds: pydicom.Dataset) -> int | None:
    """Slices in one Siemens MOSAIC image, or None when the header does not say.

    Read from NumberOfImagesInMosaic in the Siemens private group (0019,xx0A of
    ``SIEMENS MR HEADER``), else from the CSA image header (0029,xx10) through
    nibabel's CSA reader.
    """
    try:
        value: object = ds.private_block(0x0019, "SIEMENS MR HEADER")[0x0A].value
        if isinstance(value, bytes):
            value = int.from_bytes(value[:2], "little") if len(value) >= 2 else None
        number = _number(value)
        if number is not None and number >= 1:
            return int(number)
    except (KeyError, ValueError, TypeError, AttributeError):
        pass
    try:
        with warnings.catch_warnings():
            # nibabel warns on import that its DICOM readers are experimental.
            warnings.simplefilter("ignore")
            from nibabel.nicom import csareader
        csa = csareader.get_csa_header(ds, "image")
        number = _number(csareader.get_n_mosaic(csa)) if csa else None
        return int(number) if number is not None and number >= 1 else None
    except Exception:  # a malformed CSA header is as good as none
        return None


def z_range(corners: np.ndarray) -> tuple[float, float] | None:
    """Lowest and highest patient z (head-foot axis, mm) of a stack's corner points.

    The z axis points to the head in both DICOM (LPS) and NIfTI (RAS) space, so
    the range compares across series of any orientation: what a series covers
    from foot to head.
    """
    if corners.size == 0 or not np.isfinite(corners).all():
        return None
    return float(corners[:, 2].min()), float(corners[:, 2].max())


def _dicom_corners(
    positions: Sequence[tuple[float, ...]],
    iop: tuple[float, ...] | None,
    spacing: tuple[float, ...] | None,
    rows_px: float | None,
    columns_px: float | None,
) -> np.ndarray:
    """The four in-plane corners of every slice (the slice positions alone without geometry)."""
    origins = np.asarray(positions, dtype=float).reshape(-1, 3)
    if iop is None or spacing is None or not rows_px or not columns_px:
        return origins
    along_row = np.asarray(iop[:3]) * spacing[1] * (columns_px - 1)
    along_column = np.asarray(iop[3:]) * spacing[0] * (rows_px - 1)
    offsets = np.array([np.zeros(3), along_row, along_column, along_row + along_column])
    return (origins[:, None, :] + offsets[None, :, :]).reshape(-1, 3)


def _enhanced_b_values(ds: pydicom.Dataset) -> list[float]:
    """b-values of the frames of an enhanced multi-frame instance (MRDiffusionSequence)."""
    values: list[float] = []
    try:
        for item in ds.get("PerFrameFunctionalGroupsSequence") or []:
            diffusion = item.get("MRDiffusionSequence")
            if diffusion:
                value = _number(diffusion[0].get("DiffusionBValue"))
                if value is not None:
                    values.append(value)
    except (AttributeError, IndexError, KeyError, TypeError):
        return []
    return values


def _center_text(point: np.ndarray) -> str:
    """Centre of a stack in patient coordinates as ``x;y;z`` (mm, rounded)."""
    return ";".join(f"{float(value):.0f}" for value in point[:3])


def _instance_gaps(numbers: Sequence[int]) -> int | None:
    """InstanceNumbers missing between the lowest and highest present one."""
    unique = np.unique(np.asarray(numbers, dtype=int))
    if unique.size < 2:
        return None
    return int(unique[-1] - unique[0] + 1 - unique.size)


def _dicom_row(
    dataset: str, root: Path, series: _DicomSeries, problems: list[Problem]
) -> dict[str, object]:
    """Describe one DICOM series from a representative instance."""
    row = _empty_row(dataset)
    row["input_kind"] = "dicom"
    files = sorted(series.files)
    folders = {str(path.parent) for path in files}
    row["path"] = next(iter(folders)) if len(folders) == 1 else os.path.commonpath(sorted(folders))
    notes: list[str] = []
    if len(folders) > 1:
        notes.append(f"series spread over {len(folders)} folders")

    # The middle instance (by file name) represents the series, as in the
    # reference implementation. When a series holds several planes, the header
    # is read from its most frequent one; whether that plane also names the
    # series is decided further down (a multi-plane localizer is "mixed").
    geometry = {
        orientation: plane_from_iop(orientation)
        for orientation in set(series.orientations.values())
    }
    oriented = [path for path in files if path in series.orientations]
    # Tilted stacks of one series stay one plane: instances are grouped by the
    # anatomical plane nearest to their slice normal, however steep the tilt.
    nearest = {path: geometry[series.orientations[path]].nearest for path in oriented}
    labels = {path: geometry[series.orientations[path]].plane for path in oriented}
    planes = Counter(nearest.values())
    middle = files[len(files) // 2]
    tally = ", ".join(f"{name} x{count}" for name, count in sorted(planes.items()))
    dominant_share = 1.0
    if len(planes) > 1 or len(set(labels.values())) > 1:
        top = planes.most_common(1)[0][0]
        dominant_share = planes[top] / sum(planes.values())
        top_label = Counter(
            label for path, label in labels.items() if nearest[path] == top
        ).most_common(1)[0][0]
        majority = [path for path in oriented if labels[path] == top_label]
        middle = majority[len(majority) // 2]
    n_steep = sum(1 for label in labels.values() if label == "oblique")
    ds: pydicom.Dataset | None = None
    for candidate in dict.fromkeys((middle, files[0], files[-1])):
        try:
            ds = _dcmread(candidate, stop_before_pixels=True, force=candidate in series.raw)
            break
        except Exception as exc:  # any unreadable header is recorded, never raised
            problems.append(Problem("unreadable_dicom", str(candidate), type(exc).__name__))
    if ds is None:
        row["sequence"], row["sequence_confidence"] = "unknown", "low"
        row["sequence_evidence"] = "header could not be read"
        row["contrast"], row["contrast_evidence"] = "unknown", "header could not be read"
        row["plane"], row["plane_evidence"] = "unknown", "header could not be read"
        row["object_kind"] = "image"
        row["n_slices"] = len(files)
        row["problems"] = "DICOM header could not be read"
        return row

    notes.extend(series.notes)
    notes.extend(_text_issues(ds))
    modality = _text(ds.get("Modality")).upper()
    description = _text(ds.get("SeriesDescription"))
    protocol = _text(ds.get("ProtocolName"))
    sequence_name = _text(ds.get("SequenceName") or ds.get("PulseSequenceName"))
    image_type = tuple(part for part in _text(ds.get("ImageType")).split("\\"))
    n_frames = _number(ds.get("NumberOfFrames"))
    enhanced = n_frames is not None and n_frames > 1

    row["subject_id"] = _text(ds.get("PatientID")) or _text(ds.get("PatientName"))
    row["_id_source"] = "PatientID" if _text(ds.get("PatientID")) else "PatientName"
    row["_patient_name"] = _text(ds.get("PatientName"))
    row["_birth_date"] = _text(ds.get("PatientBirthDate"))
    relative = files[0].relative_to(root).parts
    row["_top_dir"] = relative[0] if len(relative) > 1 else ""
    if not row["subject_id"]:
        # Nothing links the study to other studies: it is its own subject.
        study = _text(ds.get("StudyInstanceUID"))
        row["subject_id"] = f"study-{study}" if study else ""
        notes.append(
            "no PatientID or PatientName; the study is its own subject" if study else "no PatientID"
        )
    # Branch above the patient folder, when the tree has one named after the id.
    above = files[0].parent.relative_to(root).parts
    if row["subject_id"] in above:
        row["_collection"] = "/".join(above[: above.index(str(row["subject_id"]))])
    row["study_uid"] = _text(ds.get("StudyInstanceUID"))
    row["study_description"] = _text(ds.get("StudyDescription"))
    row["series_uid"] = _text(ds.get("SeriesInstanceUID"))
    if not row["series_uid"]:
        notes.append(
            "no SeriesInstanceUID; grouped by folder, study, SOP class, modality, matrix, "
            "description and number"
        )
    row["series_number"] = _round(_number(ds.get("SeriesNumber")), 0)
    # SeriesTime is one value per series; AcquisitionTime varies per slice.
    row["acquisition_time"] = _first_time(
        ds.get(key)
        for key in ("SeriesTime", "AcquisitionTime", "AcquisitionDateTime", "ContentTime")
    )
    row["modality"] = modality
    row["body_part"] = _text(ds.get("BodyPartExamined"))
    row["series_description"] = description
    row["image_type"] = "\\".join(image_type)
    row["manufacturer"] = _text(ds.get("Manufacturer"))
    row["model"] = _text(ds.get("ManufacturerModelName"))
    row["field_strength_t"] = _round(_number(ds.get("MagneticFieldStrength")))
    row["age_at_scan"] = _round(_age_years(ds.get("PatientAge")), 2)
    row["sex"] = _sex(ds.get("PatientSex"))

    row["_date"], date_note = _first_date((key, ds.get(key)) for key in DICOM_DATE_TAGS)
    row["session_id"] = row["_date"] or row["study_uid"]
    if not row["_date"]:
        notes.append(date_note or "no study date")
    future = future_date_note(max((value for value in series.dates if value), default=""))
    if future:
        notes.append(future)
    apart = _acquired_apart(ds, image_type)
    if apart:
        notes.append(apart)

    tr = _number(
        _dicom_value(ds, "RepetitionTime", "MRTimingAndRelatedParametersSequence", "RepetitionTime")
    )
    te = _number(_dicom_value(ds, "EchoTime", "MREchoSequence", "EffectiveEchoTime"))
    ti = _number(ds.get("InversionTime"))
    row["tr_ms"], row["te_ms"], row["ti_ms"] = _round(tr), _round(te), _round(ti or None)

    iop = _floats(
        _dicom_value(
            ds, "ImageOrientationPatient", "PlaneOrientationSequence", "ImageOrientationPatient"
        ),
        6,
    )
    plane = plane_from_iop(
        iop,
        "ImageOrientationPatient, enhanced multi-frame functional groups"
        if enhanced and ds.get("ImageOrientationPatient") is None
        else "ImageOrientationPatient",
    )
    _apply_plane(row, plane)

    acquisition = _text(ds.get("MRAcquisitionType") or ds.get("VolumetricProperties")).upper()
    row["is_3d"] = {"3D": True, "2D": False}.get(acquisition, "")
    spacing = _floats(_dicom_value(ds, "PixelSpacing", "PixelMeasuresSequence", "PixelSpacing"), 2)
    thickness = _number(
        _dicom_value(ds, "SliceThickness", "PixelMeasuresSequence", "SliceThickness")
    )
    between = _number(
        _dicom_value(ds, "SpacingBetweenSlices", "PixelMeasuresSequence", "SpacingBetweenSlices")
    )
    frame_positions = _frame_positions(ds) if enhanced else []
    if enhanced and frame_positions and not series.positions:
        # Enhanced files carry their slice positions per frame, not per file.
        series.positions = list(dict.fromkeys(frame_positions))
    spacing_stats = None if len(planes) > 1 else _slice_spacing(series, iop)
    measured = None if spacing_stats is None else spacing_stats[0]
    if spacing_stats is not None:
        row["slice_spacing_spread_mm"] = _round(spacing_stats[1])
    if spacing is not None:
        row["voxel_y_mm"], row["voxel_x_mm"] = _round(spacing[0]), _round(spacing[1])
    row["voxel_z_mm"] = _round(measured if measured is not None else between or thickness)
    row["slice_thickness_mm"] = _round(thickness)
    row["n_slices"] = len(files)
    row["n_frames"] = len(files)
    if "MOSAIC" in {part.strip().upper() for part in image_type} and not enhanced:
        # One MOSAIC file is one volume: its slices are tiled in one image.
        per_mosaic = mosaic_images(ds)
        row["n_slices"] = "" if per_mosaic is None else per_mosaic
        if per_mosaic is None:
            notes.append(
                "MOSAIC: slices per mosaic not in the header (no NumberOfImagesInMosaic, no "
                f"CSA header), so n_slices is unknown; n_frames counts {len(files)} volumes"
            )
    rows_px, columns_px = _number(ds.get("Rows")), _number(ds.get("Columns"))
    if rows_px and columns_px:
        row["matrix"] = f"{int(rows_px)}x{int(columns_px)}"
    row["protocol_name"] = protocol
    row["scanning_sequence"] = _text(ds.get("ScanningSequence"))
    agent_value = ds.get("ContrastBolusAgent")
    row["contrast_agent"] = "" if agent_value is None else (_text(agent_value) or EMPTY_TAG)
    row["header_patient_id"] = _text(ds.get("PatientID"))
    row["plane_nearest"] = plane.nearest
    row["n_orientations"] = max(1, len(planes))
    if series.positions:
        row["center_mm"] = _center_text(np.mean(np.asarray(series.positions), axis=0))
        if iop is not None:
            # Through-plane coverage: the span of the slice positions plus one
            # slice. Repeated passes over a few positions (needle checks) stay short
            # however many images they hold.
            normal = np.cross(np.asarray(iop[:3]), np.asarray(iop[3:]))
            along = np.asarray(series.positions) @ normal
            row["extent_mm"] = _round(float(np.ptp(along)) + (thickness or measured or 0.0), 1)
        if len(planes) <= 1:
            corners = _dicom_corners(series.positions, iop, spacing, rows_px, columns_px)
            span = z_range(corners)
            if span is not None:
                row["z_min_mm"], row["z_max_mm"] = _round(span[0], 1), _round(span[1], 1)
                row["x_min_mm"] = _round(float(corners[:, 0].min()), 1)
                row["x_max_mm"] = _round(float(corners[:, 0].max()), 1)
    row["kernel"] = "\\".join(
        part for part in _text(ds.get("ConvolutionKernel")).split("\\") if part
    )
    side, side_why = header_side(
        {
            "ImageLaterality": _text(ds.get("ImageLaterality")),
            "Laterality": _text(ds.get("Laterality")),
            "FrameLaterality": _text(
                _functional(ds, "FrameAnatomySequence", "FrameLaterality") or ""
            ),
        }
    )
    row["_header_laterality"] = f"{side}|{side_why}" if side else ""
    if not enhanced:
        gaps = _instance_gaps(series.instance_numbers)
        row["instance_gaps"] = "" if gaps is None else gaps
    if enhanced:
        _describe_frames(
            row,
            notes,
            n_files=len(files),
            n_frames=int(n_frames or 0),
            iop=iop,
            positions=frame_positions,
        )

    texts = [("description", description), ("protocol", protocol), ("sequence name", sequence_name)]
    n_volumes = _dicom_volumes(series, image_type, int(n_frames or 0), frame_positions)
    b_values = (_enhanced_b_values(ds) if enhanced else []) or series.b_values
    shells, n_shells, top_b = b_value_facts(b_values)
    label = classify_sequence(
        texts,
        modality=modality,
        params=AcquisitionParams(
            tr_ms=tr,
            te_ms=te,
            ti_ms=ti,
            scanning_sequence=_text(ds.get("ScanningSequence")),
            image_type=image_type,
            kernel=_text(ds.get("ConvolutionKernel")),
            n_volumes=n_volumes,
            b_value=max(b_values) if b_values else None,
        ),
    )
    row["sequence"], row["sequence_evidence"] = label.label, label.evidence
    row["sequence_confidence"] = label.confidence
    row["images_per_position"] = n_volumes if n_volumes else ""
    # An ADC map is computed from the b-images; the b-value its header repeats is
    # not one of its own, so only diffusion-weighted images carry b-values.
    if label.label == "DWI" or (label.label != "ADC" and isinstance(top_b, int) and top_b > 0):
        row["b_values"], row["n_b_values"], row["max_b_value"] = shells, n_shells, top_b
    row["diffusion_role"] = diffusion_role(label.label, image_type, description, n_shells)
    agent = ds.get("ContrastBolusAgent")
    # The protocol name is often the exam protocol ("HEAD + GAD") shared by every
    # series of the study, so it is only read when there is no description.
    row["contrast"], row["contrast_evidence"] = classify_contrast(
        texts[:1] if description else texts[1:2],
        modality=modality,
        sequence=label.label,
        agent=None if agent is None else _text(agent),
    )
    kinds = {part.upper() for part in image_type}
    row["is_localizer"] = label.label in {"localizer", "calibration"}
    n_positions = len(set(series.positions)) if series.positions else len(files)
    if (
        not row["is_localizer"]
        and modality == "MR"
        and row["is_3d"] is not True
        and not enhanced
        and len(planes) <= 1
        and 0 < n_positions <= _SCANOGRAM_MAX_SLICES
        and thickness
        and (measured or between or 0) >= _SCANOGRAM_GAP * thickness
        and "EP" not in _text(ds.get("ScanningSequence")).upper()
        and label.label not in {"DWI", "ADC", "perfusion", "bold", "fieldmap"}
    ):
        row["is_localizer"] = True
        notes.append(
            f"only {n_positions} slice positions in a 2D stack: treated as a localizer (scanogram)"
        )
    spread = _number(row.get("slice_spacing_spread_mm"))
    regular = (
        len(planes) <= 1
        and row.get("instance_gaps") in ("", 0)
        and (spread is None or spread <= _MPR_SPACING_SPREAD_MM)
    )
    mpr_acquisition = mpr_is_acquisition(image_type, description, regular=regular)
    row["is_derived"] = bool(
        image_type[:1] == ("DERIVED",)
        or image_type[1:2] == ("SECONDARY",)
        or (kinds & _DERIVED_IMAGE_TYPES and not mpr_acquisition)
        or modality in _DERIVED_MODALITIES
        or label.label in {"ADC", "segmentation", "T1map"}
        or _DERIVED_NAME.search(description) is not None
    )
    secondary_capture = _text(ds.get("SOPClassUID")).startswith(_SECONDARY_CAPTURE_UID)
    # CBIS-DDSM "ROI mask images" are MG series holding binary masks; one bit
    # per pixel is a mask whatever the modality.
    named_mask = _MASK_NAME.search(description) is not None
    binary = _number(ds.get("BitsStored")) == 1
    if named_mask or binary:
        row["sequence"], row["sequence_confidence"] = "segmentation", "medium"
        row["sequence_evidence"] = (
            f"mask word in description '{description}'" if named_mask else "BitsStored 1 (binary)"
        )
        row["is_derived"] = True
    if modality in _MASK_MODALITIES or label.label == "segmentation" or named_mask or binary:
        row["object_kind"] = "mask"
    elif (
        modality in _NON_IMAGE_MODALITIES
        or (secondary_capture and modality in {"", "OT", "SC"})
        or _NON_IMAGE_NAME.search(description)
        or kinds & _NON_IMAGE_TYPES
    ):
        row["object_kind"] = "non_image"
    else:
        row["object_kind"] = "image"
    if len(planes) > 1:
        notes.append("series mixes several orientations")
        if row["is_localizer"]:
            row["plane"], row["obliquity_deg"] = "mixed", ""
            row["plane_evidence"] = f"multi-plane localizer: instances are {tally}"
        elif dominant_share < _DOMINANT_PLANE_SHARE:
            row["plane"], row["obliquity_deg"] = "mixed", ""
            row["plane_evidence"] = (
                f"series mixes orientations ({tally}); no plane holds "
                f"{_DOMINANT_PLANE_SHARE:.0%} of the instances"
            )
        else:
            row["plane_evidence"] = (
                f"{plane.evidence}; {dominant_share:.0%} of the instances share this plane "
                f"({tally})"
            )
    elif 0 < n_steep < len(labels):
        row["plane_evidence"] = (
            f"{plane.evidence}; angulated stacks: {n_steep} of {len(labels)} instances are "
            "tilted more than 30° from this plane"
        )
    if row["object_kind"] == "image" and modality in _CROSS_SECTIONAL:
        missing = [
            name
            for name, present in (
                ("ImageOrientationPatient", iop is not None),
                ("ImagePositionPatient", bool(series.positions)),
            )
            if not present
        ]
        if missing:
            notes.append(f"no {' / '.join(missing)}: plane and slice geometry unknown")
    notes.extend(_instance_notes(series))
    row["problems"] = "; ".join(notes)
    return row


def _instance_notes(series: _DicomSeries) -> list[str]:
    """Notes about the instances of one series: raw files, damage, mixed headers."""
    notes: list[str] = []
    if series.raw:
        notes.append(
            f"{len(series.raw)} file(s) without DICOM preamble/DICM prefix, read as raw datasets"
        )
    if series.damaged:
        reasons = Counter(series.damaged.values())
        names = ", ".join(path.name for path in sorted(series.damaged)[:3])
        more = f" and {len(series.damaged) - 3} more" if len(series.damaged) > 3 else ""
        notes.append(
            f"damaged instances ({names}{more}): "
            + ", ".join(f"{reason} x{count}" for reason, count in reasons.most_common())
        )
    if len(series.matrices) > 1:
        tally = ", ".join(f"{size} x{count}" for size, count in sorted(series.matrices.items()))
        notes.append(f"mixed matrix sizes in one series: {tally}")
    dates = sorted(value for value in series.dates if value)
    if len(series.descriptions) > 1 or len(series.numbers) > 1 or len(dates) > 1:
        parts: list[str] = []
        if len(series.descriptions) > 1:
            parts.append("SeriesDescription " + " / ".join(sorted(series.descriptions)))
        if len(series.numbers) > 1:
            parts.append("SeriesNumber " + " / ".join(sorted(series.numbers, key=natural_key)))
        if len(series.times) > 1:
            parts.append("SeriesTime " + " / ".join(sorted(series.times)))
        if len(dates) > 1:
            # NEMA WG12 HP_Agilent: dummy UIDs shared by scans from 13 dates.
            parts.append(f"{len(dates)} dates from {dates[0]} to {dates[-1]}")
        notes.append(
            "instances of one SeriesInstanceUID disagree (" + ", ".join(parts) + "): two "
            "series under one UID, or inconsistent headers; indexed as one row"
        )
    return notes


#: Days between StudyDate and AcquisitionDate from which a series is noted.
_APART_DAYS: Final = 2


def _acquired_apart(ds: pydicom.Dataset, image_type: Sequence[str]) -> str:
    """A note when an image series was acquired 2+ days away from its StudyDate.

    Pancreatic-CT-CBCT-SEG keeps a planning CT and cone-beam CTs of later
    treatment days in one study. The session stays the study (its StudyDate is
    the visit, and RT structures and doses refer to the images of that study);
    the note keeps the acquisition day visible. AcquisitionDate is used, else
    SeriesDate for an ORIGINAL image (a derived series gets the day it was made).
    One day apart is a scan running past midnight, not noted.
    """
    study, _ = parse_date(ds.get("StudyDate"))
    if study is None:
        return ""
    acquired, _ = parse_date(ds.get("AcquisitionDate"))
    if acquired is None:
        acquired, _ = parse_date(ds.get("AcquisitionDateTime"))
    if acquired is None and "ORIGINAL" in {part.upper() for part in image_type}:
        acquired, _ = parse_date(ds.get("SeriesDate"))
    if acquired is None or abs((acquired - study).days) < _APART_DAYS:
        return ""
    days = (acquired - study).days
    return (
        f"acquired {acquired.isoformat()} ({days:+d} days from StudyDate {study.isoformat()}); "
        "the session keeps the study date"
    )


def future_date_note(value: str, today: date | None = None) -> str:
    """A note when the ISO date *value* lies after *today* (default: the real today)."""
    if not value:
        return ""
    try:
        when = date.fromisoformat(value[:10])
    except ValueError:
        return ""
    if when <= (today or date.today()):
        return ""
    return f"date {when.isoformat()} lies in the future: a wrong or synthetic date"


def _raw_value(ds: pydicom.Dataset, tag: int) -> object:
    """The value of *tag* as stored: bytes while pydicom has not converted it yet."""
    return ds.get_item(tag).value if tag in ds else None


def _text_issues(ds: pydicom.Dataset) -> list[str]:
    """Text that does not fit its declared character set, or is longer than its VR allows.

    Checked on the raw bytes before pydicom decodes them (which replaces what it
    cannot decode silently): bytes beyond ASCII without a SpecificCharacterSet,
    bytes that are not UTF-8 under ``ISO_IR 192``, and LO values over 64
    characters.
    """
    issues: list[str] = []
    charset_value = _raw_value(ds, 0x00080005)
    if isinstance(charset_value, bytes):
        charset_value = charset_value.decode("ascii", errors="replace")
    charsets = {part.strip().upper() for part in _text(charset_value).split("\\") if part.strip()}
    for name, tag in _TEXT_TAGS:
        raw = _raw_value(ds, tag)
        if not isinstance(raw, bytes):
            continue
        raw = raw.rstrip(b" \x00")
        try:
            text = raw.decode("utf-8")
            utf8 = True
        except UnicodeDecodeError:
            text, utf8 = raw.decode("latin-1"), False
        if len(text) > _LO_MAX:
            issues.append(f"{name} has {len(text)} characters (LO allows {_LO_MAX})")
        if not any(byte >= 0x80 for byte in raw):
            continue
        if not charsets or charsets <= {"ISO_IR 6"}:
            issues.append(f"{name} holds non-ASCII bytes but no SpecificCharacterSet is declared")
        elif "ISO_IR 192" in charsets and not utf8:
            issues.append(f"{name} is not valid UTF-8 although SpecificCharacterSet is ISO_IR 192")
    return issues


def _is_image_storage(sop_class: str) -> bool:
    """Whether a SOPClassUID is a standard storage class that holds pixel data."""
    return sop_class.startswith(_IMAGE_STORAGE_ROOT) and not sop_class.startswith(
        _NON_IMAGE_STORAGE
    )


def pixel_data_issue(ds: pydicom.Dataset, size: int) -> str:
    """What is wrong with an instance's pixel data, from its header alone ('' if nothing).

    *ds* must be read with the pixel data deferred (``defer_size``), so the
    PixelData element is located but not loaded. An image storage class without
    any pixel data element is reported; for uncompressed (defined-length) pixel
    data the file must reach the end of the element, and the element must hold
    Rows x Columns x NumberOfFrames x SamplesPerPixel x BitsAllocated bits.
    Encapsulated (compressed) pixel data has no length to compare; only a full
    decode would find damage there.
    """
    element = next((ds.get_item(tag) for tag in _PIXEL_TAGS if tag in ds), None)
    if element is None:
        return "no PixelData" if _is_image_storage(_text(ds.get("SOPClassUID"))) else ""
    length = getattr(element, "length", None)
    tell = getattr(element, "value_tell", None)
    if length is None or length == _UNDEFINED_LENGTH:
        return ""
    if tell is not None and tell + length > size:
        return f"file ends inside PixelData ({max(0, size - tell)} of {length} bytes present)"
    dims = [_number(ds.get(key)) for key in ("Rows", "Columns", "BitsAllocated")]
    if element.tag != 0x7FE00010 or any(value is None for value in dims):
        return ""
    rows_px, columns_px, bits = (int(value or 0) for value in dims)
    frames = int(_number(ds.get("NumberOfFrames")) or 1)
    samples = int(_number(ds.get("SamplesPerPixel")) or 1)
    needed = (rows_px * columns_px * frames * samples * bits + 7) // 8
    if length < needed:
        return (
            f"PixelData holds {length} bytes, Rows x Columns x Frames x Samples x Bits need "
            f"{needed}"
        )
    return ""


def _dcmread(path: Path, **options: Any) -> pydicom.Dataset:
    """``pydicom.dcmread`` that also reads gzip-compressed files (``.dcm.gz``)."""
    if path.name.lower().endswith(_DICOM_GZ_SUFFIXES):
        with gzip.open(path, "rb") as handle:
            return pydicom.dcmread(cast("Any", handle), **options)
    return pydicom.dcmread(path, **options)


def _is_media_directory(ds: pydicom.Dataset) -> bool:
    """A DICOMDIR or Philips DIRFILE: a media directory, not an image."""
    meta = getattr(ds, "file_meta", None)
    classes = {_text(ds.get("SOPClassUID"))}
    if meta is not None:
        classes.add(_text(meta.get("MediaStorageSOPClassUID")))
    return MEDIA_DIRECTORY_UID in classes


def _read_instance(path: Path) -> tuple[pydicom.Dataset, bool]:
    """Read the grouping tags of one file, PixelData located but not loaded.

    A file without preamble and DICM prefix (a raw dataset) is read again with
    ``force=True`` and accepted when it names a SOP class, series or modality.

    Returns:
        The dataset and whether it was read as a raw dataset.
    """
    try:
        return _dcmread(path, defer_size=_DEFER_BYTES, specific_tags=_FAST_TAGS), False
    except InvalidDicomError:
        ds = _dcmread(path, defer_size=_DEFER_BYTES, specific_tags=_FAST_TAGS, force=True)
        if not any(ds.get(key) for key in ("SOPClassUID", "SeriesInstanceUID", "Modality")):
            raise
        return ds, True


def _describe_frames(
    row: dict[str, object],
    notes: list[str],
    *,
    n_files: int,
    n_frames: int,
    iop: tuple[float, ...] | None,
    positions: Sequence[tuple[float, ...]],
) -> None:
    """Fill ``n_slices`` and ``n_frames`` of an enhanced multi-frame series.

    ``n_frames`` counts every frame of every file (several files are assumed to
    hold equally many). ``n_slices`` counts distinct slice positions along the
    slice normal, read from the per-frame functional groups of the representative
    file; the frames beyond that are further volumes, echoes or image types
    (magnitude/phase), which the note spells out. Without per-frame positions
    ``n_slices`` stays the frame count and the note says so.
    """
    total = n_files * n_frames
    row["n_frames"] = total
    if iop is not None and positions:
        normal = np.cross(np.asarray(iop[:3]), np.asarray(iop[3:]))
        n_positions = int(np.unique(np.round(np.asarray(positions) @ normal, 2)).size)
    else:
        n_positions = 0
    files = f" in {n_files} files" if n_files > 1 else ""
    if n_positions <= 0:
        row["n_slices"] = total
        notes.append(
            f"enhanced multi-frame: {total} frames{files}; no per-frame slice positions, "
            "so n_slices counts frames"
        )
        return
    row["n_slices"] = n_positions
    repeats = total / n_positions
    if repeats > 1:
        times = f"{repeats:g}" if repeats == int(repeats) else f"{repeats:.2f}"
        notes.append(
            f"enhanced multi-frame: {total} frames{files} = {n_positions} slice positions x "
            f"{times} (volumes, echoes or image types)"
        )


def _private_number(value: object, binary_float: bool) -> float | None:
    """The first number of a private element, also when it was read as raw bytes.

    *binary_float* says the element holds a 4-byte float (Philips FL) rather than
    text numbers (GE and Siemens IS), which matters when its VR is unknown.
    """
    if isinstance(value, bytes):
        if binary_float:
            return float(np.frombuffer(value[:4], dtype="<f4")[0]) if len(value) >= 4 else None
        value = value.decode("ascii", "ignore")
    if isinstance(value, str):
        value = re.split(r"[\\\s\x00]+", value.strip("\x00 "))[0]
    elif isinstance(value, (list, tuple, MultiValue)):
        items = cast("Sequence[object]", value)
        value = items[0] if items else None
    return _number(value)


def instance_b_value(ds: pydicom.Dataset) -> float | None:
    """The diffusion b-value of one instance (s/mm²), or None when it records none.

    Read from DiffusionBValue (0018,9087), else from the vendor's private tag when
    its private creator is present: GE (0043,1039) (first value, a 10^9 offset
    removed), Siemens (0019,100C), Philips (2001,1003).
    """
    value = _number(ds.get("DiffusionBValue"))
    if value is not None:
        return value
    for creator, (creator_tag, value_tag) in _B_VALUE_TAGS.items():
        try:
            if creator_tag not in ds or value_tag not in ds:
                continue
            if _text(ds[creator_tag].value) != creator:
                continue
            binary = creator.startswith("Philips")
            number = _private_number(ds[value_tag].value, binary_float=binary)
        except (KeyError, ValueError, TypeError, AttributeError, IndexError):
            continue
        if number is None or not np.isfinite(number) or number < 0:
            continue
        while number >= 1e9:  # GE adds 10^9 to some b-values
            number -= 1e9
        return number
    return None


#: b-values closer than this (s/mm²) are one shell (995, 1000 and 1005 are b=1000).
B_SHELL_TOLERANCE: Final = 50.0


def b_value_facts(values: Sequence[float]) -> tuple[str, int | str, int | str]:
    """``b_values`` (distinct shells ``0;1400``), their number and the largest, from raw values.

    Values are rounded to the nearest :data:`B_SHELL_TOLERANCE` to form shells.
    Empty strings when no value is known.
    """
    if not values:
        return "", "", ""
    shells = sorted({int(round(value / B_SHELL_TOLERANCE) * B_SHELL_TOLERANCE) for value in values})
    return ";".join(str(shell) for shell in shells), len(shells), shells[-1]


_TRACE_WORD = re.compile(r"(?<![a-z])(?:trace\w*|isotropic|cmb|combined)(?![a-z])", re.I)
_CALCULATED_WORD = re.compile(r"(?<![a-z])(?:calc\w*|computed|synthetic|cdwi)(?![a-z])", re.I)
_DIFFUSION_MAP_WORD = re.compile(r"(?<![a-z])(?:fa|colfa|eadc|exp|md|tensor)(?![a-z])", re.I)


def diffusion_role(
    sequence: str, image_type: Sequence[str], description: str, n_b_values: int | str
) -> str:
    """What a diffusion series holds: ``acquired``, ``trace``, ``computed``, ``ADC`` or ``map``.

    Empty for a series that is not diffusion. ``acquired`` is an original series
    of b-images (one or several b-values); ``trace`` the vendor's direction-averaged
    trace image; ``computed`` a b-value calculated from others (Siemens
    ``CALC_BVALUE``); ``map`` an FA or exponential-ADC map.
    """
    if sequence == "ADC":
        return "ADC"
    if sequence != "DWI":
        return ""
    kinds = {part.strip().upper() for part in image_type}
    if kinds & {"FA", "EADC", "EXP", "TENSOR"} or _DIFFUSION_MAP_WORD.search(description):
        return "map"
    if kinds & {"CALC_BVALUE", "CALC BVALUE"} or _CALCULATED_WORD.search(description):
        return "computed"
    if kinds & {"TRACEW", "TRACE", "ISOTROPIC"} or _TRACE_WORD.search(description):
        return "trace"
    if "DERIVED" in kinds and n_b_values in ("", 0):
        return ""
    return "acquired"


def _index_dicom(
    dataset: str, root: Path, paths: Sequence[Path], problems: list[Problem]
) -> list[dict[str, object]]:
    """Group DICOM files by SeriesInstanceUID and describe each series."""
    groups: dict[str, _DicomSeries] = {}
    for path in paths:
        try:
            ds, raw = _read_instance(path)
            gz = path.name.lower().endswith(_DICOM_GZ_SUFFIXES)
            # The file size of a compressed file says nothing about its PixelData.
            size = sys.maxsize if gz else path.stat().st_size
        except Exception as exc:  # a bad file is recorded and skipped
            problems.append(Problem("unreadable_dicom", str(path), _error_text(exc)))
            continue
        if _is_media_directory(ds):
            continue  # DICOMDIR / DIRFILE: lists the files, holds no image
        uid = _text(ds.get("SeriesInstanceUID")) or _no_uid_key(path, ds)
        series = groups.setdefault(uid, _DicomSeries())
        series.files.append(path)
        if raw:
            series.raw.add(path)
        damage = pixel_data_issue(ds, size)
        if damage:
            series.damaged[path] = damage
            problems.append(Problem("damaged_dicom", str(path), damage))
        orientation = _floats(ds.get("ImageOrientationPatient"), 6)
        if orientation is not None:
            series.orientations[path] = orientation
        position = _floats(ds.get("ImagePositionPatient"), 3)
        if position is not None:
            series.positions.append(position)
        number = _number(ds.get("InstanceNumber"))
        if number is not None:
            series.instance_numbers.append(int(number))
        rows_px, columns_px = _number(ds.get("Rows")), _number(ds.get("Columns"))
        if rows_px and columns_px:
            series.matrices[f"{int(rows_px)}x{int(columns_px)}"] += 1
        series.descriptions[_text(ds.get("SeriesDescription"))] += 1
        series_number = _number(ds.get("SeriesNumber"))
        series.numbers[
            ""
            if series_number is None
            else f"{int(series_number)}"
            if series_number.is_integer()
            else f"{series_number:g}"
        ] += 1
        series.times.add(parse_time(ds.get("SeriesTime")))
        series.dates.add(_first_date((key, ds.get(key)) for key in DICOM_DATE_TAGS)[0])
        series.study = series.study or _text(ds.get("StudyInstanceUID"))
        b_value = instance_b_value(ds)
        if b_value is not None:
            series.b_values.append(b_value)
    for series in groups.values():
        for values in (series.descriptions, series.numbers):
            if "" in values and len(values) > 1:
                del values[""]  # a missing value on some instances is not a second series
    _note_split_stacks(groups)
    return [_dicom_row(dataset, root, series, problems) for series in groups.values()]


def _no_uid_key(path: Path, ds: pydicom.Dataset) -> str:
    """Group key of an instance without SeriesInstanceUID.

    Instances of one folder are kept together only when they share study, SOP
    class, modality, matrix, description and number, so unrelated files (a
    localizer, a report, a screenshot) in one folder are not one pseudo-series.
    """
    rows_px, columns_px = _number(ds.get("Rows")), _number(ds.get("Columns"))
    parts = [
        str(path.parent),
        _text(ds.get("StudyInstanceUID")),
        _text(ds.get("SOPClassUID")),
        _text(ds.get("Modality")),
        f"{rows_px or ''}x{columns_px or ''}",
        _text(ds.get("SeriesDescription")),
        _text(ds.get("SeriesNumber")),
    ]
    return "folder:" + "|".join(parts)


def _along_normal(series: _DicomSeries) -> np.ndarray | None:
    """Slice positions of a single-orientation series projected on its slice normal."""
    orientations = set(series.orientations.values())
    if len(orientations) != 1 or not series.positions:
        return None
    iop = next(iter(orientations))
    normal = np.cross(np.asarray(iop[:3]), np.asarray(iop[3:]))
    return np.round(np.asarray(series.positions) @ normal, 2)


def _note_split_stacks(groups: dict[str, _DicomSeries]) -> None:
    """Note series that are one stack split over several SeriesInstanceUIDs.

    Series of one study with the same SeriesNumber, SeriesDescription,
    orientation and matrix whose slice positions do not overlap and together
    form one evenly spaced stack were probably one series that got two UIDs
    (an export or anonymisation fault). They stay separate rows; each gets a
    note naming the other.
    """
    keyed: dict[tuple[object, ...], list[tuple[str, np.ndarray]]] = {}
    for uid, series in groups.items():
        along = _along_normal(series)
        if along is None or uid.startswith("folder:"):
            continue
        orientation = tuple(round(v, 3) for v in next(iter(series.orientations.values())))
        key = (
            series.study,
            tuple(sorted(series.numbers)),
            tuple(sorted(series.descriptions)),
            orientation,
            tuple(sorted(series.matrices)),
        )
        keyed.setdefault(key, []).append((uid, along))
    partners: dict[str, list[str]] = {}
    for members in keyed.values():
        for i, (first, along_a) in enumerate(members):
            for second, along_b in members[i + 1 :]:
                if _one_stack(along_a, along_b):
                    partners.setdefault(first, []).append(second)
                    partners.setdefault(second, []).append(first)
    for uid, others in partners.items():
        groups[uid].notes.append(
            f"one stack split over {len(others) + 1} SeriesInstanceUIDs: same SeriesNumber, "
            f"description and geometry, consecutive slice positions (other UID: "
            f"{', '.join(others)})"
        )


def _one_stack(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether two stacks of slice positions do not overlap and form one even stack.

    Each part must be a stack itself (two or more positions) with the spacing of
    the whole: two single-position objects (topograms, RT dose grids) a few mm
    apart are not one stack.
    """
    a, b = np.unique(first), np.unique(second)
    if a.size < 2 or b.size < 2 or set(a.tolist()) & set(b.tolist()):
        return False  # shared positions: echoes, b-values or repeats, not one stack
    steps = np.diff(np.sort(np.concatenate([a, b])))
    median = float(np.median(steps))
    tolerance = max(0.1, 0.1 * median)
    own = [float(np.median(np.diff(part))) for part in (a, b)]
    return (
        median > 0
        and float(np.ptp(steps)) <= tolerance
        and all(abs(step - median) <= tolerance for step in own)
    )


# --------------------------------------------------------------------------- #
# NIfTI / BIDS
# --------------------------------------------------------------------------- #


@dataclass
class _Tables:
    """BIDS tables found in the dataset, keyed for lookup per image."""

    scans: dict[str, dict[str, str]] = field(default_factory=lambda: {})
    sessions: dict[tuple[str, str], dict[str, str]] = field(default_factory=lambda: {})
    participants: dict[str, dict[str, str]] = field(default_factory=lambda: {})


def _read_tsv(path: Path, problems: list[Problem]) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            return [
                {str(key): str(value or "") for key, value in record.items() if key}
                for record in csv.DictReader(handle, delimiter="\t")
            ]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        problems.append(Problem("unreadable_table", str(path), type(exc).__name__))
        return []


def _load_tables(paths: Sequence[Path], problems: list[Problem]) -> _Tables:
    tables = _Tables()
    for path in paths:
        name = path.name.lower()
        if name.endswith("_scans.tsv"):
            for record in _read_tsv(path, problems):
                if record.get("filename"):
                    tables.scans[str((path.parent / record["filename"]).resolve())] = record
        elif name.endswith("_sessions.tsv"):
            for record in _read_tsv(path, problems):
                if record.get("session_id"):
                    tables.sessions[(path.parent.name, record["session_id"])] = record
        elif name == "participants.tsv":
            for record in _read_tsv(path, problems):
                participant = record.get("participant_id", "")
                if participant:
                    key = participant if participant.startswith("sub-") else f"sub-{participant}"
                    tables.participants[key] = record
    return tables


#: A follow-up stored as a subject of its own: ``sub-009fu``, ``sub-olf07fu``, ``sub-12fu2``.
_FOLLOWUP_SUBJECT = re.compile(r"(sub-[A-Za-z0-9]*?[0-9])(?:fu|FU)([0-9]{0,2})")


def followup_subjects(root: Path, paths: Iterable[Path]) -> dict[str, tuple[str, str]]:
    """BIDS subjects that are a follow-up visit of another subject: ``{fu: (base, visit)}``.

    ``sub-009fu`` next to ``sub-009`` (ds005713, ds007345 document the
    convention in their README) is the second visit of sub-009, not another
    person. Conservative: only when the base subject exists in the same dataset
    and neither has session folders or ``ses-`` entities (sessions would need
    their own mapping). Subject folders below ``derivatives/`` do not count.
    """
    with_session: dict[str, bool] = {}
    for path in paths:
        parts = path.relative_to(root).parts
        for position, part in enumerate(parts[:-1]):
            if part.lower() in _DERIVED_DIRS:
                break
            if re.fullmatch(r"sub-[A-Za-z0-9]+", part):
                session = "_ses-" in path.name or any(
                    other.lower().startswith("ses-") for other in parts[position + 1 : -1]
                )
                with_session[part] = with_session.get(part, False) or session
                break
    found: dict[str, tuple[str, str]] = {}
    for subject, has_session in with_session.items():
        match = _FOLLOWUP_SUBJECT.fullmatch(subject)
        if match is None or has_session:
            continue
        base = match.group(1)
        if base in with_session and not with_session[base]:
            found[subject] = (base, f"fu{match.group(2)}")
    return found


def _strip_nifti_suffix(name: str) -> str:
    lower = name.lower()
    if is_volume_file(lower):
        return strip_volume_suffix(name)
    if lower.endswith(".nii.gz"):
        return name[:-7]
    if lower.endswith(".nii"):
        return name[:-4]
    return name.rsplit(".", 1)[0] if "." in name else name


def _bids_entities(stem: str) -> tuple[dict[str, str], str]:
    """Split a BIDS file stem into its ``key-value`` entities and the suffix."""
    entities: dict[str, str] = {}
    suffix = ""
    for part in stem.split("_"):
        key, dash, value = part.partition("-")
        if dash and key.isalnum() and value:
            entities[key] = value
        else:
            suffix = part
    return entities, suffix


def _remove_token(text: str, token: str) -> str:
    """Remove the first whole-token occurrence of *token* from a file stem."""
    if not token:
        return text
    pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", re.IGNORECASE)
    return pattern.sub(" ", text, count=1)


def _load_sidecar(path: Path, problems: list[Problem]) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        problems.append(Problem("unreadable_sidecar", str(path), type(exc).__name__))
        return None
    return cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else None


@dataclass
class _Sidecars:
    """The JSON files of a dataset, loaded once, and which of them describe an image.

    BIDS metadata follows the inheritance principle: a JSON file applies to every
    image below its folder whose entities include its own and whose suffix is
    the same (``T1w.json`` at the dataset root, ``sub-01/sub-01_T1w.json`` for
    every T1w of sub-01). :meth:`for_image` merges them from the dataset folder
    down, the nearest (most specific) value winning.
    """

    root: Path
    files: set[Path]
    problems: list[Problem]
    by_folder: dict[Path, list[Path]] = field(default_factory=lambda: {})
    bids_roots: set[Path] = field(default_factory=lambda: set())
    cache: dict[Path, dict[str, Any] | None] = field(default_factory=lambda: {})
    used: set[Path] = field(default_factory=lambda: set())

    def __post_init__(self) -> None:
        for path in sorted(self.files):
            self.by_folder.setdefault(path.parent, []).append(path)
            if path.name == "dataset_description.json":
                self.bids_roots.add(path.parent)

    def load(self, path: Path) -> dict[str, Any] | None:
        """The JSON object in *path* (None and one recorded problem when unreadable)."""
        if path not in self.cache:
            self.cache[path] = _load_sidecar(path, self.problems)
        return self.cache[path]

    def for_image(
        self, path: Path, stem: str, entities: dict[str, str], suffix: str
    ) -> tuple[dict[str, Any], list[Path], bool]:
        """Merged sidecar of one image, the files it came from, and whether one was unreadable.

        A non-BIDS image (no ``sub`` entity) has only its same-stem sidecar.
        """
        own = path.with_name(f"{stem}.json")
        if "sub" not in entities or not suffix:
            candidates = [own] if own in self.files else []
        else:
            folders = [path.parent, *path.parent.parents]
            if self.root in folders:
                folders = folders[: folders.index(self.root) + 1]
            top = next(
                (i for i, folder in enumerate(folders) if folder in self.bids_roots),
                len(folders) - 1,
            )
            candidates = []
            for folder in reversed(folders[: top + 1]):
                applicable: list[tuple[int, Path]] = []
                for candidate in self.by_folder.get(folder, []):
                    keys, candidate_suffix = _bids_entities(candidate.name[:-5])
                    if candidate_suffix == suffix and all(
                        entities.get(key) == value for key, value in keys.items()
                    ):
                        applicable.append((len(keys), candidate))
                candidates.extend(candidate for _, candidate in sorted(applicable))
        merged: dict[str, Any] = {}
        unreadable = False
        for candidate in candidates:
            loaded = self.load(candidate)
            if loaded is None:
                unreadable = True
                continue
            merged.update(loaded)
            self.used.add(candidate)
        return merged, candidates, unreadable


def _slice_axis(affine: np.ndarray, sidecar: dict[str, Any]) -> int:
    """Voxel axis along which the slices were acquired (2 when unknown)."""
    iop = _floats(sidecar.get("ImageOrientationPatientDICOM"), 6)
    if iop is None:
        return 2
    normal = np.cross(np.asarray(iop[:3]), np.asarray(iop[3:]))
    normal = normal * np.array([-1.0, -1.0, 1.0])  # DICOM LPS -> NIfTI RAS
    directions = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    return int(np.argmax(np.abs(normal @ directions)))


def _phase_axis(affine: np.ndarray, sidecar: dict[str, Any], letter: str) -> int:
    """NIfTI voxel axis of the phase-encoding direction ``i`` / ``j`` of the DICOM slice.

    ``PhaseEncodingAxis`` names a direction of the DICOM image plane (``i`` along
    its rows, ``j`` along its columns). That is the NIfTI axis of the same index
    only while the volume keeps the DICOM voxel order; a resliced or reoriented
    image (ds005713: a sagittal Philips 3D T1 stored slice axis first) puts it
    elsewhere. With ``ImageOrientationPatientDICOM`` the axis most parallel to
    that direction is used.
    """
    index = "ij".index(letter)
    iop = _floats(sidecar.get("ImageOrientationPatientDICOM"), 6)
    if iop is None:
        return index
    direction = np.asarray(iop[3 * index : 3 * index + 3]) * np.array([-1.0, -1.0, 1.0])
    norms = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.all(norms > 0):
        return index
    return int(np.argmax(np.abs(direction @ (affine[:3, :3] / norms))))


def _nifti_vs_sidecar(
    image: nib.Nifti1Image, shape: tuple[int, ...], zooms: list[float], sidecar: dict[str, Any]
) -> list[str]:
    """Contradictions between a NIfTI header and its own sidecar or between its two affines.

    Only fields that must agree are compared: SpacingBetweenSlices against the
    voxel size along the slice axis, and ReconMatrixPE against the image size
    along PhaseEncodingAxis. The slice axis is the voxel axis most parallel to
    the slice normal of ``ImageOrientationPatientDICOM`` (dcm2niix reorients
    coronal and sagittal volumes, so it is not always the third); without that
    field the third axis is assumed. SliceThickness
    is not compared, because overlapping or gapped slices make it differ from
    the voxel spacing legitimately.
    """
    issues: list[str] = []
    spacing = _number(sidecar.get("SpacingBetweenSlices"))
    if spacing is not None and len(zooms) >= 3:
        voxel = zooms[_slice_axis(np.asarray(image.affine, dtype=float), sidecar)]
        if abs(spacing - voxel) > max(0.05, 0.05 * voxel):
            issues.append(
                f"spacing: sidecar SpacingBetweenSlices {spacing:g} mm vs NIfTI slice "
                f"spacing {voxel:.3g} mm"
            )
    recon = _number(sidecar.get("ReconMatrixPE"))
    letter = _text(sidecar.get("PhaseEncodingAxis"))
    axis = (
        _phase_axis(np.asarray(image.affine, dtype=float), sidecar, letter)
        if letter in {"i", "j"}
        else None
    )
    if recon is not None and axis is not None and len(shape) > axis and int(recon) != shape[axis]:
        issues.append(
            f"dimensions: sidecar ReconMatrixPE {int(recon)} vs NIfTI size {shape[axis]} "
            f"along PhaseEncodingAxis {letter} (voxel axis {axis})"
        )
    header = image.header
    qform, qcode = header.get_qform(coded=True)
    sform, scode = header.get_sform(coded=True)
    if qform is not None and sform is not None and int(qcode) > 0 and int(scode) > 0:
        size = np.asarray([*shape[:3], 1, 1, 1][:3], dtype=float) - 1.0
        corners = np.array(
            [[i, j, k, 1.0] for i in (0, size[0]) for j in (0, size[1]) for k in (0, size[2])]
        )
        apart = float(np.max(np.linalg.norm((corners @ (qform - sform).T)[:, :3], axis=1)))
        if apart > _QFORM_SFORM_TOLERANCE_MM:
            issues.append(f"qform_sform: qform and sform place voxels up to {apart:.1f} mm apart")
    return issues


_GZIP_FEXTRA: Final = 0x04


def nifti_size_issue(path: Path, image: nib.Nifti1Image, shape: Sequence[int]) -> str:
    """Whether a NIfTI file holds less voxel data than its header promises ('' if not).

    Cheap checks only: a ``.nii`` file must be at least ``vox_offset`` plus the
    voxel bytes long; a ``.nii.gz`` file's gzip trailer records the
    uncompressed size (modulo 2**32), which must match. A gzip file with extra
    header fields (BGZF, several members) has no single trailer to trust and is
    not checked. A wrong CRC or a damaged stream whose trailer survived needs
    a full read: ``check_dataset(deep_check=True)``.
    """
    try:
        # nibabel keeps the data offset on the array proxy, not in the loaded header.
        offset = int(getattr(image.dataobj, "offset"))  # noqa: B009
        bits = int(image.header["bitpix"])  # pyright: ignore[reportIndexIssue]
        size = path.stat().st_size
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return ""
    expected = offset + (int(np.prod(np.asarray(shape, dtype=np.int64))) * bits + 7) // 8
    lower = path.name.lower()
    if lower.endswith(".nii"):
        if size < expected:
            return f"truncated: the file holds {size} bytes, the header needs {expected}"
        return ""
    if not lower.endswith(".nii.gz") or size < 18:
        return ""
    try:
        with path.open("rb") as handle:
            head = handle.read(4)
            handle.seek(-4, os.SEEK_END)
            stored = int.from_bytes(handle.read(4), "little")
    except OSError:
        return ""
    if head[:2] != b"\x1f\x8b" or head[3] & _GZIP_FEXTRA:
        return ""
    if stored != expected % 2**32:
        return (
            f"truncated or damaged: the gzip stream ends with an uncompressed size of {stored} "
            f"bytes, the header needs {expected}"
        )
    return ""


def _scanner_space(image: nib.Nifti1Image | None) -> bool:
    """Whether a NIfTI's affine is in scanner coordinates (code 1, x = 0 the table centre).

    True for other formats (MetaImage, NRRD keep the DICOM origin).

    An aligned or template affine (sform code 2-4) or none at all (code 0) places
    the head anywhere (LEMON sub-010036 GRE: x +2..+167 mm), so its side is unknown.
    """
    if image is None:
        return True
    header = image.header
    sform, qform = int(header["sform_code"]), int(header["qform_code"])
    return (sform if sform > 0 else qform) == 1


def _scaling_issue(path: Path, image: nib.Nifti1Image) -> list[str]:
    """A note when ``scl_slope`` / ``scl_inter`` cannot scale voxels.

    NaN in both (nibabel's "unscaled") and a zero slope mean no scaling; an
    infinite value, or a NaN intercept under a real slope, is invalid. The
    values are read from the file's own header bytes: nibabel replaces invalid
    ones in the header it returns.
    """
    try:
        with ImageOpener(str(path)) as handle:
            raw = type(image.header).from_fileobj(handle)
        slope = float(raw["scl_slope"])  # pyright: ignore[reportIndexIssue]
        inter = float(raw["scl_inter"])  # pyright: ignore[reportIndexIssue]
    except Exception:  # an unreadable header was reported when the image was loaded
        return []
    invalid = np.isinf(slope) or np.isinf(inter)
    invalid |= bool(np.isfinite(slope) and slope != 0 and np.isnan(inter))
    if not invalid:
        return []
    return [f"invalid scaling: scl_slope {slope:g}, scl_inter {inter:g}"]


def _channel_name(layout: Layout, path: Path, case: object, n_volumes: int | None) -> str:
    """The ``dataset.json`` channel name of an image in an MSD / nnU-Net folder, or ''.

    nnU-Net names one file per channel (``case_0001_0002``: channel 2); an MSD
    file holds every channel in its 4th dimension, so a single-channel task
    (``{"0": "MRI"}``) names the file and a multi-channel one names none.
    """
    names = layout.channels.get(path.parent, {})
    if not names or case is None:
        return ""
    channel = getattr(case, "channel", None)
    if channel is not None:
        return names.get(channel, "")
    if len(names) == 1 and (n_volumes or 1) == 1:
        return next(iter(names.values()))
    return ""


def nibabel_geometry(path: Path, kind: str) -> tuple[tuple[int, ...], list[float], np.ndarray, str]:
    """Shape, voxel size and affine of an MGH, MINC, Analyze, PAR/REC or ECAT image.

    Read from the header only. A PAR file is read without its REC data file
    (a note says when the REC is missing); ECAT voxel sizes come from the
    affine, since its header has none.
    """
    note = ""
    if kind == "parrec":
        from nibabel.parrec import PARRECHeader

        with path.open(encoding="latin-1") as handle:
            header = PARRECHeader.from_fileobj(handle, permit_truncated=True)
        shape = tuple(int(size) for size in header.get_data_shape())
        affine = np.asarray(header.get_affine(origin="scanner"), dtype=float)
        zooms = [float(value) for value in header.get_zooms()[:3]]
        if not any(path.with_suffix(ext).exists() for ext in (".REC", ".rec")):
            note = "PAR header without its REC data file"
        return shape, zooms, affine, note
    image = cast("Any", nib.ecat.load(str(path)) if kind == "ecat" else nib.load(str(path)))
    shape = tuple(int(size) for size in image.shape)
    affine = np.asarray(image.affine, dtype=float)
    try:
        zooms = [float(value) for value in image.header.get_zooms()[:3]]
    except AttributeError:
        zooms = [float(value) for value in np.linalg.norm(affine[:3, :3], axis=0)]
    return shape, zooms, affine, note


#: Labels a SeriesDescription can name without contradicting a BIDS suffix.
_NOT_A_CONTRADICTION: Final = frozenset(
    {"unknown", "other", "localizer", "calibration", "segmentation"}
)
_DIXON_FAMILY: Final = frozenset({"T1", "T2", "PD", "DIXON"})


#: BIDS ``acq-`` labels that name a plane.
_ACQ_PLANES: Final = {
    "axial": "axial",
    "ax": "axial",
    "tra": "axial",
    "transverse": "axial",
    "coronal": "coronal",
    "cor": "coronal",
    "sagittal": "sagittal",
    "sag": "sagittal",
}
_MP2RAGE_PARTS: Final = frozenset({"MP2RAGE_INV1", "MP2RAGE_INV2", "T1map"})


def _suffix_against_description(
    label: SequenceLabel, suffix: str, description: str, modality: str, notes: list[str]
) -> SequenceLabel:
    """The sidecar's SeriesDescription wins over a BIDS suffix it clearly contradicts.

    openneuro-ds004265 stores FLAIR and SWI scans as ``acq-FLAIR1_T1w`` with the
    SeriesDescription ``cs_3D_Brain_VIEW_FLAIR_SHC``. When the description alone
    names another sequence with high confidence (a sequence word, not a vendor
    term), that label is used with medium confidence and a note; check_dataset
    still reports ``sequence_name_vs_content`` for the suffix.
    """
    described = classify_sequence([("description", description)], modality=modality or "MR")
    labels = {label.label, described.label}
    if (
        # A field map (fmap/*_epi) is acquired with the DWI or BOLD sequence it
        # corrects, so its description names that sequence legitimately.
        label.label == "fieldmap"
        or described.confidence != "high"
        or described.label in _NOT_A_CONTRADICTION
        or label.label in _NOT_A_CONTRADICTION
        or len(labels) == 1
        or (labels <= _DIXON_FAMILY and "DIXON" in labels)
        # The MP2RAGE images all carry the protocol's "t1" in their description.
        or (label.label in _MP2RAGE_PARTS and described.label == "T1")
    ):
        return label
    notes.append(
        f"BIDS suffix _{suffix} says {label.label}, the SeriesDescription '{description}' "
        f"says {described.label}: labelled by the description"
    )
    return SequenceLabel(
        described.label,
        f"{described.evidence}; contradicts the BIDS suffix _{suffix} ({label.label})",
        "medium",
    )


def read_bvals(path: Path, stem: str, root: Path) -> list[float]:
    """The b-values of a diffusion image from its ``.bval`` file, or [] without one.

    The file beside the image (``sub-01_dwi.bval``, dcm2niix's ``<name>.bval``)
    is used, else, for a BIDS ``_dwi`` image, a ``dwi.bval`` at the dataset root.
    """
    candidates = [path.with_name(f"{stem}.bval")]
    if stem.lower().endswith("_dwi"):
        candidates.append(root / "dwi.bval")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        values = [_number(token) for token in text.split()]
        return [value for value in values if value is not None and value >= 0]
    return []


class _GrayordinateData(Exception):  # noqa: N818  # a signal, not an error
    """Raised inside :func:`_nifti_row` for a CIFTI-2 file (no voxel geometry)."""


def _seconds_to_ms(value: object) -> float | None:
    number = _number(value)
    return None if number is None else round(number * 1000.0, 3)


def _nifti_row(
    dataset: str,
    root: Path,
    path: Path,
    sidecars: _Sidecars,
    tables: _Tables,
    problems: list[Problem],
    layout: Layout | None = None,
    followups: dict[str, tuple[str, str]] | None = None,
) -> dict[str, object]:
    """Describe one NIfTI, MetaImage or NRRD image from its header, name, sidecar and tables.

    *followups* maps follow-up subjects (``sub-009fu``) to their base subject and
    visit label (:func:`followup_subjects`).
    """
    layout = layout or Layout()
    followups = followups or {}
    followed_up = False
    row = _empty_row(dataset)
    row["path"] = str(path)
    notes: list[str] = []
    stem = _strip_nifti_suffix(path.name)
    folders = path.relative_to(root).parts[:-1]
    entities, suffix = _bids_entities(stem) if stem.startswith("sub-") else ({}, "")
    subject_dirs = [i for i, part in enumerate(folders) if re.fullmatch(r"sub-[A-Za-z0-9]+", part)]
    is_bids = "sub" in entities or bool(subject_dirs)
    volume_kind = (
        ("metaimage" if path.name.lower().endswith((".mha", ".mhd")) else "nrrd")
        if is_volume_file(path.name)
        else NIBABEL_FORMATS.get(path.suffix.lower(), "nifti")
        if not path.name.lower().endswith((".nii", ".nii.gz"))
        else "cifti"
        if _CIFTI.search(path.name)
        else "nifti"
    )
    row["input_kind"] = "bids" if is_bids else volume_kind

    sidecar, sources, unreadable = sidecars.for_image(path, stem, entities, suffix)
    if unreadable:
        notes.append("sidecar could not be read")
    elif not sources and is_bids and path.name.lower().endswith((".nii", ".nii.gz")):
        # FreeSurfer .mgz and other non-NIfTI derivatives never carry a sidecar.
        notes.append("no JSON sidecar")

    # ---- subject, session, derived ------------------------------------------
    derived = any(part.lower() in _DERIVED_DIRS for part in folders)
    session = ""
    subject_dir = ""
    name_text = stem
    case = None if is_bids else layout.cases.get(path)
    collection_override: str | None = None
    if case is not None:
        # "T1/IXI002-Guys-0828-T1.nii.gz", "imagesTr/la_003.nii.gz": the folder holds
        # many cases; the subject is the case id at the start of the file name.
        datatype = ""
        subject = case.subject
        name_text = case.name_text
        in_name = _SESSION_IN_NAME.search(stem)
        if in_name is not None:
            session = in_name.group(1)
            name_text = _remove_token(name_text, session)
        if MASK_CONTAINER.fullmatch(case.container) or path.parent in layout.mask_dirs:
            derived = True
        above = [part for part in folders[:-1] if not ANNOTATION_DIR.fullmatch(part)]
        # Held-out cases (imagesTs) are their own collection; training images,
        # labels and per-channel copies of one case stay one subject.
        held_out = case.split in {"test", "validation"}
        collection_override = "/".join([*above, case.split] if held_out else above)
        notes.append(f"subject '{subject}' from the file name in folder '{case.container}'")
        if path.parent in layout.uid_dirs:
            notes.append(
                "file named by a DICOM UID: one scan per file, each its own subject (the "
                "patient behind it is not recorded)"
            )
    elif is_bids:
        subject = f"sub-{entities['sub']}" if "sub" in entities else folders[subject_dirs[-1]]
        session_dir = next((part for part in folders if part.lower().startswith("ses-")), "")
        session = f"ses-{entities['ses']}" if "ses" in entities else session_dir
        below = folders[subject_dirs[-1] + 1 :] if subject_dirs else folders[-1:]
        extra = [
            part
            for part in below
            if not part.lower().startswith("ses-") and part.lower() not in _BIDS_DATATYPES
        ]
        if extra:
            derived = True
            notes.append(f"in non-BIDS folder '{'/'.join(extra)}'")
        if _DERIVED_ENTITIES & set(entities):
            derived = True
        if "sub" not in entities:
            notes.append("file name is not BIDS")
        if not session and subject in followups:
            base, visit = followups[subject]
            notes.append(
                f"follow-up subject '{subject}' read as visit '{visit}' of '{base}' (the base "
                "subject exists in this dataset; check the README if this is not the convention)"
            )
            subject, session = base, visit
            followed_up = True
        elif not session and subject in {base for base, _ in followups.values()}:
            session = "baseline"
            notes.append("visit 'baseline': a '<subject>fu' folder holds this subject's follow-up")
        datatype = next((part for part in reversed(folders) if part in _BIDS_DATATYPES), "")
    else:
        datatype = ""
        parents = list(folders)
        # A processing folder below a subject or session folder (``Patient-001/
        # week-044/HD-GLIO-AUTO-segmentation/registered``) holds processed copies of
        # that subject's images: they stay with the subject and session above it.
        cut = next(
            (
                i
                for i, part in enumerate(parents)
                if _PROCESSING_DIR.search(_words(part))
                and any(
                    _SUBJECT_DIR.fullmatch(above) or _is_session_dir(above) for above in parents[:i]
                )
            ),
            None,
        )
        if cut is not None:
            derived = True
            notes.append(
                f"in processing folder '{'/'.join(parents[cut:])}': a processed copy, "
                "treated as derived"
            )
            parents = parents[:cut]
        elif _PROCESSED_NAME.search(_words(stem)):
            derived = True
            notes.append("file name marks a processed copy (skull-stripped, registered ...)")
        # WMH 2017 "<case>/orig/" and "<case>/pre/": versions of one case's images.
        if parents and root.joinpath(*parents) in layout.version_dirs:
            version = parents.pop()
            if version.lower() not in {"orig", "original", "raw"}:
                derived = True
                notes.append(f"in version folder '{version}': a preprocessed copy, derived")
        while parents and parents[-1].lower() in _DERIVED_DIRS | _MASK_DIRS:
            derived = True
            parents.pop()
        subject = parents[-1] if parents else ""
        subject_dir = "/".join(parents)
        if len(parents) >= 2 and _is_session_dir(parents[-1]):
            remainder = _remove_token(_remove_token(stem, parents[-2]), parents[-1])
            # "P1/T1/P1_T1_FLAIR.nii.gz": T1 is a timepoint folder. In
            # "sub1/T1/image.nii.gz" the folder names the sequence instead.
            if classify_sequence([("filename", remainder)]).label != "unknown" or not re.fullmatch(
                r"[tT][12]", parents[-1]
            ):
                subject, session = parents[-2], parents[-1]
                subject_dir = "/".join(parents[:-1])
                name_text = remainder
        dated = [i for i, part in enumerate(parents) if is_date_label(part)]
        if not session and parents and dated and dated[-1] == len(parents) - 1 == 0:
            # "15.01.2021/T1.nii.gz": a date folder is a visit, never the subject.
            session, subject, subject_dir = parents[0], "", ""
        elif (
            not session
            and dated
            and dated[-1] >= 1
            and not any(_SUBJECT_DIR.fullmatch(part) for part in parents[dated[-1] + 1 :])
        ):
            # "MSB-0231/15.01.2021/nifti/T1.nii.gz": the subject is the folder above
            # the visit date, whatever its name looks like.
            at = dated[-1]
            subject, session = parents[at - 1], parents[at]
            subject_dir = "/".join(parents[:at])
            name_text = _remove_token(_remove_token(stem, subject), session)
        if not session and len(parents) >= 2 and not _SUBJECT_DIR.fullmatch(parents[-1]):
            # "Patient-001/week-044/nifti/T1.nii.gz": the subject is the nearest
            # subject-like folder above, the session the timepoint folder below it.
            above = [i for i, part in enumerate(parents[:-1]) if _SUBJECT_DIR.fullmatch(part)]
            if above:
                subject = parents[above[-1]]
                subject_dir = "/".join(parents[: above[-1] + 1])
                below = parents[above[-1] + 1 :]
                # "sub1/T1/image.nii.gz": a T1/T2 folder names the sequence here.
                if _is_session_dir(below[0]) and not re.fullmatch(r"[tT][12]", below[0]):
                    session = below[0]
                name_text = _remove_token(_remove_token(stem, subject), session)
        if not session:
            in_name = _SESSION_IN_NAME.search(stem)
            if in_name is not None:
                session = in_name.group(1)
            name_text = _remove_token(_remove_token(stem, subject), session)
        if not subject:
            in_file = _SUBJECT_IN_NAME.search(stem)
            subject = in_file.group(1) if in_file is not None else root.name
            source = "the file name" if in_file is not None else "the dataset folder name"
            notes.append(f"no subject folder; subject taken from {source}")
            name_text = _remove_token(_remove_token(stem, subject), session)
    row["subject_id"], row["session_id"] = subject, session
    if is_bids:
        above_subject = list(folders[: subject_dirs[-1]]) if subject_dirs else []
    else:
        above_subject = subject_dir.split("/")[:-1] if subject_dir else []
    # An annotation tree (additional_annotations/observer_o3/training/...) holds
    # extra segmentations of cases indexed elsewhere: same collection, same people.
    above_subject = [part for part in above_subject if not ANNOTATION_DIR.fullmatch(part)]
    # A derivatives tree holds the same people again, not another collection.
    for position, part in enumerate(above_subject):
        if part.lower() in _DERIVED_DIRS:
            above_subject = above_subject[:position]
            break
    row["_collection"] = (
        "/".join(above_subject) if collection_override is None else collection_override
    )

    # ---- header --------------------------------------------------------------
    plane = PlaneResult("unknown", None, "image header could not be read")
    issues: list[str] = []
    n_volumes: int | None = None
    try:
        image: nib.Nifti1Image | None = None
        if volume_kind == "cifti":
            raise _GrayordinateData
        if volume_kind == "nifti":
            image = cast("nib.Nifti1Image", nib.load(str(path)))
            if image.affine is None:  # a CIFTI-2 file without a CIFTI suffix
                raise _GrayordinateData
            shape = tuple(int(size) for size in image.shape)
            zooms = [float(value) for value in image.header.get_zooms()[:3]]
            affine = np.asarray(image.affine, dtype=float)
        elif volume_kind in NIBABEL_FORMATS.values():
            shape, zooms, affine, note = nibabel_geometry(path, volume_kind)
            if note:
                notes.append(note)
        else:
            header = read_volume_header(path)
            shape, zooms, affine = header.shape, list(header.zooms), header.affine
        n_volumes = shape[3] if len(shape) > 3 else 1
        if image is not None:
            damage = nifti_size_issue(path, image, shape)
            if damage:
                notes.append(damage)
                problems.append(Problem("damaged_nifti", str(path), damage))
            notes.extend(_scaling_issue(path, image))
        determinant = float(np.linalg.det(affine[:3, :3])) if affine.shape[0] >= 3 else 0.0
        if not np.isfinite(determinant) or abs(determinant) < 1e-12:
            notes.append(
                "degenerate affine (determinant 0): orientation and voxel positions unknown"
            )
        plane = plane_from_affine(affine, shape)
        if len(shape) >= 2:
            row["matrix"] = f"{shape[0]}x{shape[1]}"
        if len(shape) >= 3:
            middle_voxel = np.array([(size - 1) / 2 for size in shape[:3]] + [1.0])
            row["center_mm"] = _center_text((affine @ middle_voxel)[:3])
            grid = np.array(
                [
                    [i, j, k, 1.0]
                    for i in (0, shape[0] - 1)
                    for j in (0, shape[1] - 1)
                    for k in (0, shape[2] - 1)
                ]
            )
            corners = (grid @ affine.T)[:, :3]
            span = z_range(corners) if abs(determinant) >= 1e-12 else None
            if span is not None:
                row["z_min_mm"], row["z_max_mm"] = _round(span[0], 1), _round(span[1], 1)
            if span is not None and _scanner_space(image):
                # RAS to the DICOM (LPS) convention of the index: +x is the patient's left.
                row["x_min_mm"] = _round(float(-corners[:, 0].max()), 1)
                row["x_max_mm"] = _round(float(-corners[:, 0].min()), 1)
        if image is not None:
            issues.extend(_nifti_vs_sidecar(image, shape, zooms, sidecar))
        if len(zooms) >= 3:
            row["voxel_x_mm"], row["voxel_y_mm"], row["voxel_z_mm"] = (_round(z) for z in zooms)
            row["slice_thickness_mm"] = _round(max(zooms))
        if len(shape) >= 3:
            row["n_slices"] = shape[2]
            row["extent_mm"] = _round(shape[2] * zooms[2], 1)
        if len(shape) > 3 and shape[3] > 1:
            notes.append(f"4D file with {shape[3]} volumes")
    except _GrayordinateData:
        volume_kind = "cifti"
        notes.append(
            "CIFTI-2 grayordinate data (surface vertices and voxels), not a voxel volume: "
            "no plane or geometry"
        )
    except Exception as exc:  # truncated, missing annex content, not NIfTI ...
        problems.append(Problem("unreadable_nifti", str(path), _error_text(exc)))
        what = "NIfTI" if volume_kind == "nifti" else "image"
        notes.append(f"{what} header could not be read ({type(exc).__name__})")

    # ---- sidecar and tables --------------------------------------------------
    iop = sidecar.get("ImageOrientationPatientDICOM")
    if isinstance(iop, list) and len(cast("list[object]", iop)) == 6:
        plane = plane_from_iop(
            cast("list[float]", iop), "ImageOrientationPatientDICOM in the JSON sidecar"
        )
    _apply_plane(row, plane)
    named_plane = (
        _ACQ_PLANES.get(str(entities.get("acq", "")).lower()) if "sub" in entities else None
    )
    if named_plane and plane.nearest in _ACQ_PLANES.values() and named_plane != plane.nearest:
        # MSC02 ses-struct02 acq-coronal_veno: the header geometry is sagittal. The
        # plane follows the header; the conflict is said, never hidden.
        row["plane_evidence"] = (
            f"{plane.evidence}, but the BIDS name says acq-{entities['acq']} ({named_plane})"
        )
        notes.append(
            f"plane conflict: the file name says {named_plane} (acq-{entities['acq']}), the "
            f"image geometry is {plane.nearest}; check the orientation before using it as "
            f"{named_plane}"
        )
    row["plane_nearest"] = plane.nearest
    row["n_orientations"] = 1
    row["header_issues"] = " | ".join(issues)
    row["bids_suffix"] = suffix if "sub" in entities else ""
    row["name_text"] = "" if "sub" in entities else name_text.strip(" _-.")
    row["protocol_name"] = _text(sidecar.get("ProtocolName"))
    row["scanning_sequence"] = _text(sidecar.get("ScanningSequence"))
    agent_value = sidecar.get("ContrastBolusAgent")
    row["contrast_agent"] = "" if agent_value is None else (_text(agent_value) or EMPTY_TAG)
    row["header_patient_id"] = _text(sidecar.get("PatientID"))
    acquisition = _text(sidecar.get("MRAcquisitionType")).upper()
    row["is_3d"] = {"3D": True, "2D": False}.get(acquisition, "" if plane.is_3d is None else True)
    thickness = _number(sidecar.get("SliceThickness"))
    if thickness is not None:
        row["slice_thickness_mm"] = _round(thickness)

    scan = tables.scans.get(str(path.resolve()), {})
    session_record = tables.sessions.get((subject, session), {})
    participant = tables.participants.get(subject, {})
    candidates = [
        ("sidecar AcquisitionDateTime", sidecar.get("AcquisitionDateTime")),
        ("sidecar AcquisitionDate", sidecar.get("AcquisitionDate")),
        ("sidecar StudyDate", sidecar.get("StudyDate")),
        ("scans.tsv acq_time", scan.get("acq_time")),
        ("sessions.tsv acq_time", session_record.get("acq_time")),
    ]
    row["_date"], date_note = _first_date(candidates)
    if date_note:
        notes.append(date_note)
    # ``ses-20181104``: the label is the date when no header or table gives one.
    label_date, label_note = session_label_date(session) if session else (None, "")
    if label_note:
        notes.append(label_note)
    if not row["_date"] and label_date is not None:
        row["_date"] = label_date.isoformat()
    future = future_date_note(str(row["_date"]))
    if future:
        notes.append(future)

    tr = _seconds_to_ms(sidecar.get("RepetitionTime"))
    te = _seconds_to_ms(sidecar.get("EchoTime"))
    ti = _seconds_to_ms(sidecar.get("InversionTime"))
    row["tr_ms"], row["te_ms"], row["ti_ms"] = _round(tr), _round(te), _round(ti or None)
    description = _text(sidecar.get("SeriesDescription"))
    image_type = tuple(_text(sidecar.get("ImageType")).split("\\")) if sidecar else ()
    row["series_description"] = description
    row["image_type"] = "\\".join(image_type)
    row["study_uid"] = _text(sidecar.get("StudyInstanceUID"))
    row["series_uid"] = _text(sidecar.get("SeriesInstanceUID"))
    row["series_number"] = _round(_number(sidecar.get("SeriesNumber")), 0)
    row["acquisition_time"] = _first_time(
        (
            sidecar.get("AcquisitionTime"),
            sidecar.get("AcquisitionDateTime"),
            sidecar.get("SeriesTime"),
            scan.get("acq_time"),
        )
    )
    row["body_part"] = _text(sidecar.get("BodyPartExamined"))
    row["manufacturer"] = _text(sidecar.get("Manufacturer"))
    row["model"] = _text(sidecar.get("ManufacturersModelName"))
    row["field_strength_t"] = _round(_number(sidecar.get("MagneticFieldStrength")))
    # participants.tsv holds the age at the first visit: a follow-up stored as its
    # own subject (sub-009fu) takes its age from the sidecar only.
    age = (
        _age_years(session_record.get("age"))
        or (None if followed_up else _age_years(participant.get("age")))
        or _age_years(sidecar.get("PatientAge"))
    )
    row["age_at_scan"] = _round(age, 2)
    row["sex"] = _sex(participant.get("sex")) or _sex(sidecar.get("PatientSex"))

    # ---- labels --------------------------------------------------------------
    modality = _text(sidecar.get("Modality")).upper()
    if not modality and datatype:
        modality = "MR" if datatype in _MR_DATATYPES else "PT" if datatype == "pet" else ""
    texts = [("description", description), ("protocol", _text(sidecar.get("ProtocolName")))]
    if not is_bids or "sub" not in entities:
        texts.append(("filename", name_text))
        if folders and folders[-1] != subject and folders[-1] != session:
            texts.append(("folder", folders[-1]))
    channel_name = _channel_name(layout, path, case, n_volumes)
    if channel_name:
        texts.append(("dataset.json channel", channel_name))
        if not modality and channel_name.strip().upper() in {"MR", "MRI"}:
            modality = "MR"
    label = classify_sequence(
        texts,
        modality=modality,
        bids_suffix=suffix,
        params=AcquisitionParams(
            tr_ms=tr,
            te_ms=te,
            ti_ms=ti,
            scanning_sequence=_text(sidecar.get("ScanningSequence")),
            image_type=image_type,
            n_volumes=n_volumes,
        ),
        bids_entities=entities if "sub" in entities else None,
    )
    if "sub" in entities and suffix and description:
        label = _suffix_against_description(label, suffix, description, modality, notes)
    mask_folder = next(
        (
            part
            for part in reversed(folders)
            if MASK_CONTAINER.fullmatch(part) or ANNOTATION_DIR.fullmatch(part)
        ),
        path.parent.name if path.parent in layout.mask_dirs else "",
    )
    image_of_mask = layout.linked_masks.get(path)
    if image_of_mask is not None and label.label != "segmentation":
        label = SequenceLabel(
            "segmentation",
            f"folder '{path.parent.name}': segmentation of "
            f"{image_of_mask.parent.name}/{image_of_mask.name}",
            "high",
        )
    elif mask_folder and label.label == "unknown":
        label = SequenceLabel("segmentation", f"folder '{mask_folder}' holds labels", "medium")
    elif label.label == "unknown" and case is not None and n_volumes and n_volumes > 1:
        names = layout.channels.get(path.parent, {})
        if len(names) > 1:
            if not modality and all(
                classify_sequence([("channel", name)]).label in MR_LABELS for name in names.values()
            ):
                modality = "MR"
            label = SequenceLabel(
                "unknown",
                f"{n_volumes} channels in one file ({', '.join(names[k] for k in sorted(names))}"
                ", dataset.json)",
                "low",
            )
    row["sequence"], row["sequence_evidence"] = label.label, label.evidence
    row["sequence_confidence"] = label.confidence
    if not modality:
        modality = (
            "MR"
            if label.label in MR_LABELS
            else {"CT": "CT", "PET": "PT", "XR": "CR"}.get(label.label, "")
        )
    row["modality"] = modality
    agent = sidecar.get("ContrastBolusAgent")
    row["contrast"], row["contrast_evidence"] = classify_contrast(
        texts[:1] if description else texts[1:],
        modality=modality,
        sequence=label.label,
        ce_entity=entities.get("ce", ""),
        agent=None if agent is None else _text(agent),
    )
    kinds = {part.upper() for part in image_type}
    row["is_localizer"] = label.label in {"localizer", "calibration"}
    mpr_acquisition = mpr_is_acquisition(image_type, description, regular=True)
    row["is_derived"] = bool(
        derived
        or label.label in {"segmentation", "ADC", "T1map"}
        or "DERIVED" in kinds
        or (kinds & _DERIVED_IMAGE_TYPES and not mpr_acquisition)
        or _DERIVED_NAME.search(description) is not None
    )
    row["object_kind"] = "mask" if label.label == "segmentation" else "image"
    if "sub" in entities:
        row["run"], row["acq"] = entities.get("run", ""), entities.get("acq", "")
        row["ses"] = entities.get("ses", "")
        row["bids_entities"] = "_".join(
            f"{key}-{value}" for key, value in entities.items() if key != "sub"
        )
    row["images_per_position"] = n_volumes if n_volumes else ""
    b_values = read_bvals(path, stem, root)
    shells, n_shells, top_b = b_value_facts(b_values)
    if b_values and (
        label.label == "DWI" or (label.label != "ADC" and isinstance(top_b, int) and top_b > 0)
    ):
        row["b_values"], row["n_b_values"], row["max_b_value"] = shells, n_shells, top_b
    row["diffusion_role"] = diffusion_role(label.label, image_type, description, n_shells)
    if volume_kind == "cifti":
        row["object_kind"] = "non_image"
        row["input_kind"] = "bids" if is_bids else "cifti"
    row["problems"] = "; ".join(notes)
    return row


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #


#: PatientID / PatientName values that anonymisers write for everyone (``ANONYMOUS``,
#: ``0000``). ``ANON0042`` is a pseudonym of one person and does not match.
GENERIC_ID: Final = re.compile(
    r"^(?:anon|anonymous|anonymi[sz]ed|unknown|removed|de-?identified|patient|0+|x+|-+|n/?a|"
    r"none)$",
    re.IGNORECASE,
)
#: Marker of the note on rows whose PatientID was split (read by check_dataset).
SHARED_ID_NOTE: Final = "shared PatientID"


def _person_name(value: object) -> str:
    """Family and first given name of a DICOM PersonName, case and punctuation ignored."""
    parts = [re.sub(r"[^a-z0-9]", "", part.lower()) for part in str(value).split("^")[:2]]
    return "^".join(part for part in parts if part)


def _name_groups(names: pd.Series) -> pd.Series:
    """PatientNames grouped into people: one key per group of names of one person.

    Two names are one person when their family names agree (``1033^6657^ISPY1``
    and ``1033^I-Spy1`` in ISPY1; not a placeholder family such as ``ANON^A``
    vs ``ANON^B``) or one contains the other once case and
    punctuation are dropped (``MRI-DIR-zzmeatphantom`` and
    ``MRI-DIR-MRI-DIR-zzmeatphantom``). Empty names stay empty.
    """
    distinct = sorted({_person_name(name) for name in names} - {""})
    parent = {name: name for name in distinct}

    def find(name: str) -> str:
        while parent[name] != name:
            name = parent[name]
        return name

    for i, first in enumerate(distinct):
        for second in distinct[i + 1 :]:
            flat_a, flat_b = first.replace("^", ""), second.replace("^", "")
            family = first.split("^")[0]
            same_family = family == second.split("^")[0] and not _is_generic_name(family)
            if same_family or flat_a in flat_b or flat_b in flat_a:
                parent[find(second)] = find(first)

    def person(name: object) -> str:
        key = _person_name(name)
        return find(key) if key else ""

    return names.map(person)


def _split_shared_patient_ids(frame: pd.DataFrame) -> None:
    """Split a DICOM subject whose PatientID is shared by different people.

    A PatientID (or, without one, a PatientName) groups every series carrying
    it. That merges different people when an anonymiser wrote one value for
    everyone (``ANONYMOUS``, ``0000``) or when an id was reused. One subject is
    split into ``<id>-p1``, ``<id>-p2`` ... by the first secondary key whose
    values differ among its series: PatientName (different family names, and
    neither name containing the other; see :func:`_name_groups`), then
    PatientBirthDate. When all series name one and the same person, nothing is
    split (MIDI-B jitters birth dates per study). For a placeholder id, PatientSex and
    finally the top folder below the dataset root (``Patient_A/``,
    ``Patient_B/``) are tried as well, as long as no study lies in two folders.
    A real id whose series differ only in sex stays one subject (check_dataset
    reports ``sex_differs``). Every split row gets a ``shared PatientID`` note
    naming the key, never the values; genuine same-person exports, whose
    names and birth dates agree, are left alone.
    """
    dicom = (col(frame, "input_kind") == "dicom") & col(frame, "_id_source").isin(
        ["PatientID", "PatientName"]
    )
    for subject, group in rows(frame, dicom).groupby("subject_id", sort=False):
        placeholder = GENERIC_ID.fullmatch(str(subject).strip()) is not None
        names = _name_groups(col(group, "_patient_name"))
        real_names = {name for name in names if name and not _is_generic_name(name)}
        if len(real_names) == 1:
            # One named person: birth dates jittered per study (MIDI-B) do not
            # make several people of one name and id.
            continue
        keys: list[tuple[str, pd.Series]] = [
            ("PatientName", names),
            ("PatientBirthDate", col(group, "_birth_date").astype(str).str.strip()),
        ]
        if placeholder:
            keys.append(("PatientSex", col(group, "sex").astype(str)))
            folders = col(group, "_top_dir").astype(str)
            studies = rows(group, col(group, "study_uid") != "")
            one_folder_per_study = bool(
                (studies.groupby("study_uid")["_top_dir"].nunique() <= 1).all()
            )
            if one_folder_per_study and bool((folders != "").all()):
                keys.append(("patient folder", folders))
        for name, values in keys:
            if cast("pd.Series", values[values != ""]).nunique() < 2:
                continue
            ordered = sorted(
                dict.fromkeys(values[group.sort_values("path").index]),
                key=lambda value: (value == "", value),
            )
            labels = {value: f"{subject}-p{number}" for number, value in enumerate(ordered, 1)}
            frame.loc[group.index, "subject_id"] = values.map(labels)
            reason = "a placeholder" if placeholder else "one id"
            _add_note(
                frame,
                pd.Series(frame.index.isin(group.index), index=frame.index),
                f"{SHARED_ID_NOTE} '{subject}' ({reason}) carries {len(ordered)} different "
                f"{name} values: split into {', '.join(labels.values())} by {name}",
            )
            break


#: Marker of the note on rows whose PatientID may be one of several of one person.
SPLIT_ID_NOTE: Final = "possibly one person under several PatientIDs"
#: Tokens of a PatientID that name a side, a mammography view or an abnormality.
_VIEW_TOKENS: Final = frozenset(
    {
        "left",
        "right",
        "l",
        "r",
        "cc",
        "mlo",
        "ml",
        "lm",
        "lmo",
        "xccl",
        "xccm",
        "at",
        "fb",
        "sio",
        "calc",
        "mass",
    }
)
_ID_CORE = re.compile(r"([A-Za-z]+)[-_ ]?(\d{3,})")


def _id_core(subject: str) -> str:
    """The person part of a PatientID that also names a side or view, or ''.

    ``Calc-Training_P_00016_LEFT_CC_2`` -> ``P_00016``: CBIS-DDSM puts the
    abnormality, the side and the view into the id of one woman.
    """
    tokens = [token.lower() for token in re.split(r"[-_ ]+", subject) if token]
    if not set(tokens) & (_VIEW_TOKENS - {"calc", "mass"}):
        return ""
    cores = [f"{m.group(1).upper()}_{m.group(2)}" for m in _ID_CORE.finditer(subject)]
    cores = [core for core in cores if core.split("_")[0].lower() not in _VIEW_TOKENS]
    return max(cores, key=len) if cores else ""


def _is_generic_name(name: object) -> bool:
    return GENERIC_ID.fullmatch(str(name).replace("^", "")) is not None


def _note_split_patient_ids(frame: pd.DataFrame) -> None:
    """Note DICOM subjects that may be one person under several PatientIDs.

    Two signals, neither merges anything: the same PatientName (family and
    first given name, not a placeholder) with the same PatientBirthDate under
    different ids, and ids that share a person part once side, view and
    abnormality tokens are taken out (CBIS-DDSM). check_dataset reports
    ``split_patient_id``.
    """
    dicom = rows(frame, col(frame, "input_kind") == "dicom")
    if dicom.empty:
        return
    names = col(dicom, "_patient_name").map(_person_name)
    births = col(dicom, "_birth_date").astype(str).str.strip()
    keyed = pd.DataFrame(
        {
            "subject": col(dicom, "subject_id").astype(str),
            "person": names + "|" + births,
            "core": col(dicom, "subject_id").astype(str).map(_id_core),
        },
        index=dicom.index,
    )
    usable = (names != "") & (births != "") & ~names.map(_is_generic_name)
    for column, mask, why in (
        ("person", usable, "same PatientName and PatientBirthDate"),
        ("core", keyed["core"] != "", "same id once side, view and abnormality are taken out"),
    ):
        part = keyed[mask]
        for _, group in part.groupby(column, sort=False):
            subjects = sorted(set(group["subject"]), key=natural_key)
            if len(subjects) < 2:
                continue
            for subject in subjects:
                others = [other for other in subjects if other != subject]
                shown = ", ".join(others[:5]) + (
                    f" and {len(others) - 5} more" if len(others) > 5 else ""
                )
                _add_note(
                    frame,
                    pd.Series(
                        frame.index.isin(group.index[group["subject"] == subject]),
                        index=frame.index,
                    ),
                    f"{SPLIT_ID_NOTE} ({why}): {shown}",
                )


def _assign_collections(frame: pd.DataFrame) -> None:
    """Fill ``collection`` and keep subjects of different collections apart.

    A collection is the branch of the dataset folder above the subject folders
    (``cross_sectional/raw``, ``longitudinal/raw``). With a single branch the
    column stays empty. With several, folder-named subjects get the collection
    as a prefix: ``cross_sectional/raw/patient01`` and
    ``longitudinal/raw/patient01`` are different people. DICOM subjects keep
    their PatientID, which identifies a person wherever the files lie.
    """
    raw = col(frame, "_collection").astype(str)
    if raw.nunique() <= 1:
        frame["collection"] = ""
        return
    frame["collection"] = raw.replace("", ".")
    by_folder = (col(frame, "input_kind") != "dicom") & (raw != "")
    prefixed = raw + "/" + col(frame, "subject_id").astype(str)
    frame.loc[by_folder, "subject_id"] = prefixed[by_folder]


def _any_label(labels: pd.Series) -> bool:
    return bool((labels != "").any())


def _all_dated(dates: pd.Series) -> bool:
    return bool(dates.notna().all())


def _add_note(frame: pd.DataFrame, mask: pd.Series, note: str) -> None:
    """Append *note* to the ``problems`` cell of the rows selected by *mask*."""
    existing = cast("pd.Series", col(frame, "problems")[mask]).astype(str)
    frame.loc[mask, "problems"] = (existing + "; " + note).str.removeprefix("; ")


#: StudyDescription words naming a timepoint of a treatment (after :func:`normalise`).
_TIMEPOINT_WORD = re.compile(
    r"(?<![a-z])(?:(pre|intra|peri|post) ?(?:op|operative|operatively|surgery|surgical|"
    r"resection|treatment|therapy|tx)|(baseline|screening)|(follow ?up))(?![a-z])"
)


def timepoint_word(description: str) -> str:
    """The treatment timepoint a StudyDescription names (``preop``, ``baseline`` ...), or ''.

    ``Pre-op``, ``preoperative`` and ``PRE SURGERY`` all give ``pre``-something;
    the returned word is canonical so two spellings of one timepoint compare equal.
    """
    match = _TIMEPOINT_WORD.search(normalise(description))
    if match is None:
        return ""
    if match.group(1):
        return f"{match.group(1)}-op/treatment"
    return match.group(2) or "follow-up"


def image_time_span(group: pd.DataFrame) -> tuple[str, str] | None:
    """Earliest and latest acquisition time of the original image series of a group.

    Masks, reports and derived series are left out: their times are when they
    were made (a segmentation hours later), not when the patient was scanned.
    Falls back to all image series, and gives None when none has a time.
    """
    images = rows(group, col(group, "object_kind") == "image")
    original = rows(images, col(images, "is_derived").astype(str) != "True")
    for part in (original, images):
        times = sorted(str(value) for value in col(part, "acquisition_time") if str(value))
        if times:
            return times[0], times[-1]
    return None


def _spans_apart(a: tuple[str, str] | None, b: tuple[str, str] | None) -> bool:
    """True when two time spans are both known and do not overlap."""
    return a is not None and b is not None and (a[1] < b[0] or b[1] < a[0])


def study_mr_vendor(group: pd.DataFrame) -> str:
    """The MR manufacturer of a study's original image series, or '' if not one known."""
    images = rows(
        group,
        (col(group, "modality") == "MR")
        & (col(group, "object_kind") == "image")
        & (col(group, "is_derived").astype(str) != "True"),
    )
    vendors = {
        str(value).strip().split(" ")[0].lower()
        for value in col(images, "manufacturer")
        if str(value).strip()
    }
    return next(iter(vendors)) if len(vendors) == 1 else ""


#: A same-day study with at most this many images in all is a fragment of the
#: exam beside it (CPTAC C3L-03622: one image of a reformat stored as a study).
FRAGMENT_MAX_IMAGES: Final = 3
#: ... and the study it sits beside holds at least this many times as many images.
FRAGMENT_RATIO: Final = 10
#: Values of ``study_relation``.
STUDY_SEPARATE: Final = "separate exam"
STUDY_SAME_EXAM: Final = "same exam"
STUDY_COPY: Final = "copy"
STUDY_FRAGMENT: Final = "fragment"


def study_key(description: object) -> str:
    """StudyDescription with case and punctuation ignored (``MRI_L_Spine`` = ``MRI LSpine``)."""
    return re.sub(r"[^a-z0-9]+", "", str(description).lower())


def _image_rows(group: pd.DataFrame) -> pd.DataFrame:
    return rows(group, col(group, "object_kind") == "image")


def _n_images(group: pd.DataFrame) -> int:
    images = _image_rows(group)
    frames = cast("pd.Series", pd.to_numeric(col(images, "n_frames"), errors="coerce"))
    slices = cast("pd.Series", pd.to_numeric(col(images, "n_slices"), errors="coerce"))
    return int(frames.fillna(slices).fillna(1).sum())


def _series_keys(group: pd.DataFrame) -> set[tuple[str, ...]]:
    """What one image series of a study shares with its copy in another study.

    Description, series number, slice count, acquisition time, scanner and stack
    centre: a copy repeats all of them, two exams on one day hardly ever do.
    """
    images = _image_rows(group)
    return {
        tuple(str(value) for value in values)
        for values in zip(
            col(images, "series_description").map(study_key),
            col(images, "series_number"),
            col(images, "n_slices"),
            col(images, "acquisition_time"),
            col(images, "manufacturer"),
            col(images, "center_mm"),
            strict=True,
        )
    }


def _copies_and_fragments(
    studies: list[str], parts: dict[str, pd.DataFrame]
) -> dict[str, tuple[str, str]]:
    """Same-day studies that are a copy or a fragment of another: ``{uid: (kind, main uid)}``.

    A **copy** holds only image series that the main study also holds (see
    :func:`_series_keys`): one exam stored twice under two StudyInstanceUIDs, with
    or without a series missing (ACRIN 300). A **fragment** holds at most
    :data:`FRAGMENT_MAX_IMAGES` images in all, beside a study from the same
    scanner maker with at least :data:`FRAGMENT_RATIO` times as many. The main
    study is the larger one (more images, then more series, then index order).
    """
    size = {uid: (_n_images(parts[uid]), len(_image_rows(parts[uid]))) for uid in studies}
    ordered = sorted(studies, key=lambda uid: size[uid], reverse=True)
    keys = {uid: _series_keys(parts[uid]) for uid in studies}
    makers = {
        uid: {str(value).split(" ")[0].lower() for value in col(parts[uid], "manufacturer")} - {""}
        for uid in studies
    }
    found: dict[str, tuple[str, str]] = {}
    mains: list[str] = []
    for uid in ordered:
        n_images, n_series = size[uid]
        timed = all(key[3] for key in keys[uid])
        main = next((main for main in mains if keys[uid] <= keys[main]), None)
        beside = next(
            (
                main
                for main in mains
                if size[main][0] >= FRAGMENT_RATIO * n_images
                and not (makers[uid] and makers[main] and not makers[uid] & makers[main])
            ),
            None,
        )
        if main is not None and n_series and timed:
            found[uid] = (STUDY_COPY, main)
        elif beside is not None and n_series and n_images <= FRAGMENT_MAX_IMAGES:
            found[uid] = (STUDY_FRAGMENT, beside)
        elif mains and not n_series:
            # Reports or segmentations only: they belong to the exam, not a visit.
            found[uid] = (STUDY_SAME_EXAM, mains[0])
        else:
            mains.append(uid)
    return found


def _same_date_components(
    studies: list[str],
    words: dict[str, str],
    spans: dict[str, tuple[str, str] | None],
    vendors: dict[str, str] | None = None,
    described: dict[str, str] | None = None,
    scanners: dict[str, str] | None = None,
) -> list[list[str]]:
    """Group same-date studies into exams; see :func:`_split_same_date_studies`.

    Every pair not clearly separate is merged (union-find), so a study that
    interleaves with two others joins them. Groups are ordered by their first
    scan time.
    """
    vendors = vendors or {}
    described = described or {}
    scanners = scanners or {}
    parent = {uid: uid for uid in studies}

    def find(uid: str) -> str:
        while parent[uid] != uid:
            uid = parent[uid]
        return uid

    for i, first in enumerate(studies):
        for second in studies[i + 1 :]:
            apart = _spans_apart(spans[first], spans[second])
            separate = (
                (
                    bool(words[first])
                    and bool(words[second])
                    and words[first] != words[second]
                    and apart
                )
                or (
                    study_key(described.get(first, "")) != study_key(described.get(second, ""))
                    and apart
                    and not _one_sitting(first, second, spans, scanners)
                )
                or (
                    bool(vendors.get(first))
                    and bool(vendors.get(second))
                    and vendors.get(first) != vendors.get(second)
                )
            )
            if not separate:
                parent[find(second)] = find(first)
    components: dict[str, list[str]] = {}
    for uid in studies:
        components.setdefault(find(uid), []).append(uid)

    def start(members: list[str]) -> str:
        times = [span[0] for span in (spans[uid] for uid in members) if span is not None]
        return min(times) if times else "99"

    return sorted(components.values(), key=start)


#: Studies on one scanner whose scans follow within this many minutes are one
#: sitting (UPENN-GBM: a routine and a spectroscopy study minutes apart; a spine
#: exam stored as C-, T- and L-spine studies).
SAME_SITTING_GAP_MIN: Final = 15


def _minutes(text: str) -> float | None:
    parsed = parse_time(text)
    if not parsed:
        return None
    hours, minutes, seconds = (int(part) for part in parsed.split(":"))
    return hours * 60 + minutes + seconds / 60


def _one_sitting(
    first: str,
    second: str,
    spans: dict[str, tuple[str, str] | None],
    scanners: dict[str, str],
) -> bool:
    """Two studies acquired on one scanner model, one right after the other."""
    a, b = spans[first], spans[second]
    model = scanners.get(first, "")
    if a is None or b is None or not model or model != scanners.get(second, ""):
        return False
    starts = [_minutes(a[0]), _minutes(b[0])]
    ends = [_minutes(a[1]), _minutes(b[1])]
    if None in starts or None in ends:
        return False
    gap = max(starts) - min(ends)  # type: ignore[type-var]  # None ruled out above
    return gap <= SAME_SITTING_GAP_MIN


def study_scanner(group: pd.DataFrame) -> str:
    """Manufacturer and model of a study's original image series, or '' if not one."""
    images = rows(
        group,
        (col(group, "object_kind") == "image") & (col(group, "is_derived").astype(str) != "True"),
    )
    scanners = {
        f"{maker} {model}".strip().lower()
        for maker, model in zip(col(images, "manufacturer"), col(images, "model"), strict=True)
        if str(model).strip()
    }
    return next(iter(scanners)) if len(scanners) == 1 else ""


def _describe_study(uid: str, part: pd.DataFrame) -> str:
    description = next((str(d) for d in col(part, "study_description") if str(d)), "")
    return f"'{description}' ({uid})" if description else uid


def _split_same_date_studies(frame: pd.DataFrame) -> None:
    """Make each DICOM exam its own session; keep the date as ``visit_id``.

    DICOM sessions start out keyed by patient and study date. Studies of one
    patient and date are then sorted out:

    - a **copy** (every image series also in another study of that date: one exam
      stored twice, ACRIN 300) and a **fragment** (at most
      :data:`FRAGMENT_MAX_IMAGES` images, CPTAC C3L-03622) join the session of
      the study they belong to; ``study_relation`` says ``copy`` / ``fragment``
      and ``related_study_uid`` names that study;
    - the remaining studies are **separate exams** (own session) when their
      StudyDescriptions differ and the acquisition times of their original image
      series do not interleave (an abdomen CT and a chest CT, CPTAC C3L-03743;
      a pre- and an intra-operative study on one shifted date, ReMIND), or when
      their MR series come from scanners of different manufacturers (dcm_qa's
      ``DEV``: a GE and a Siemens study);
    - otherwise they are one exam stored as several studies (``same exam``):
      interleaved scan times, one description (UPENN-GBM's repeated
      ``BRAIN^ROUTINE`` studies of one visit; the same exam under two UIDs with
      identical times, cmb-mml), or one sitting on one scanner model (scans within
      :data:`SAME_SITTING_GAP_MIN` minutes: UPENN-GBM routine + spectroscopy).

    Separate exams get the session label ``<date>_<StudyDescription>``, ordered by
    time on that date; ``session_date`` stays the date, and ``visit_id`` keeps the
    date for every study of that day, so a visit can still be counted.
    """
    dicom = (
        (col(frame, "input_kind") == "dicom")
        & (col(frame, "_date") != "")
        & (col(frame, "study_uid") != "")
    )
    for _, group in rows(frame, dicom).groupby(["subject_id", "_date"], sort=False):
        studies = list(dict.fromkeys(col(group, "study_uid")))
        if len(studies) < 2:
            continue
        subject_mask = dicom & col(frame, "subject_id").eq(group["subject_id"].iloc[0])
        day = str(group["_date"].iloc[0])
        parts = {uid: rows(group, col(group, "study_uid") == uid) for uid in studies}
        frame.loc[subject_mask & col(frame, "study_uid").isin(studies), "visit_id"] = day
        attached = _copies_and_fragments(studies, parts)
        for uid, (kind, main) in attached.items():
            mask = subject_mask & (col(frame, "study_uid") == uid)
            if kind == STUDY_SAME_EXAM:
                frame.loc[mask, "study_relation"] = kind
                frame.loc[mask, "related_study_uid"] = main
                continue
            frame.loc[mask, "study_relation"] = kind
            frame.loc[mask, "related_study_uid"] = main
            what = (
                "the same series as"
                if kind == STUDY_COPY
                else f"only {_n_images(parts[uid])} image(s), beside"
            )
            word = "study stored twice" if kind == STUDY_COPY else "fragment study"
            _add_note(
                frame,
                mask,
                f"{word}: it holds {what} study {_describe_study(main, parts[main])} "
                "of the same day; counted with that study, not as an exam of its own",
            )
        mains = [uid for uid in studies if uid not in attached]
        described = {
            uid: next((str(d) for d in col(parts[uid], "study_description") if str(d)), "")
            for uid in mains
        }
        words = {uid: timepoint_word(described[uid]) for uid in mains}
        spans = {uid: image_time_span(parts[uid]) for uid in mains}
        vendors = {uid: study_mr_vendor(parts[uid]) for uid in mains}
        scanners = {uid: study_scanner(parts[uid]) for uid in mains}
        ordered = _same_date_components(mains, words, spans, vendors, described, scanners)
        for members in ordered:
            for uid, (_, main) in attached.items():
                if main in members:
                    members.append(uid)
        merged = [members for members in ordered if len([m for m in members if m in mains]) > 1]
        for members in merged:
            mask = subject_mask & col(frame, "study_uid").isin(
                [uid for uid in members if uid in mains]
            )
            frame.loc[mask, "study_relation"] = STUDY_SAME_EXAM
            _add_note(
                frame,
                mask,
                f"one exam stored as {len([m for m in members if m in mains])} studies on "
                "this day (same description, interleaved scan times, or one sitting on one "
                "scanner): one session",
            )
        if len(ordered) < 2:
            continue
        labels: list[str] = []
        for members in ordered:
            description = next(
                (str(d) for uid in members for d in col(parts[uid], "study_description") if str(d)),
                "",
            )
            slug = re.sub(r"[^A-Za-z0-9]+", "-", description).strip("-") or "study"
            label = f"{day}_{slug}"
            labels.append(label if label not in labels else f"{label}-{len(labels) + 1}")
        names = ", ".join(labels)
        makers = sorted({vendors[uid] for uid in mains if vendors[uid]})
        timepoints = {words[uid] for uid in mains if words[uid]}
        reason = (
            f"their MR series come from scanners of different manufacturers ({', '.join(makers)})"
            if len(makers) > 1
            else "their descriptions name different timepoints and their scan times do not "
            "interleave"
            if len(timepoints) > 1
            else "their descriptions differ and their scan times do not interleave"
        )
        for label, members in zip(labels, ordered, strict=True):
            mask = subject_mask & col(frame, "study_uid").isin(members)
            frame.loc[mask, "session_id"] = label
            separate = mask & col(frame, "study_uid").isin(mains)
            # One of several exams that day, even when stored as several studies.
            frame.loc[separate, "study_relation"] = STUDY_SEPARATE
            _add_note(
                frame,
                mask,
                f"same-date studies kept apart ({names}): {reason}; each is its own exam",
            )


def _studies(n: int, one: str = "study is", many: str = "studies are") -> str:
    return f"{n} {one if n == 1 else many}"


def same_day_studies(frame: pd.DataFrame) -> dict[str, Any]:
    """How the DICOM studies sharing a patient and date were sorted out, in counts and words.

    Returns:
        ``n_days`` (patient-days with 2+ studies), ``n_separate_exams`` (exams,
        i.e. sessions, that share their day with another exam), ``n_same_exam``
        (studies merged as parts of one exam), ``n_copies`` (studies stored
        twice), ``n_fragments`` and
        ``note``: one plain sentence, or '' when no day holds two studies.
    """
    dicom = rows(frame, (col(frame, "input_kind") == "dicom") & (col(frame, "study_uid") != ""))
    studies = dicom.drop_duplicates(["subject_id", "study_uid"])
    relation = col(studies, "study_relation").astype(str)
    days = rows(studies, relation != "").drop_duplicates(["subject_id", "visit_id"])
    counts = {
        "n_days": len(days),
        "n_separate_exams": int(
            rows(studies, relation == STUDY_SEPARATE)
            .drop_duplicates(["subject_id", "session_id"])
            .shape[0]
        ),
        "n_same_exam": int((relation == STUDY_SAME_EXAM).sum()),
        "n_copies": int((relation == STUDY_COPY).sum()),
        "n_fragments": int((relation == STUDY_FRAGMENT).sum()),
    }
    if not counts["n_days"]:
        return {**counts, "note": ""}
    parts: list[str] = []
    if counts["n_separate_exams"]:
        parts.append(
            _studies(counts["n_separate_exams"], "separate exam shares", "separate exams share")
            + " their day with another exam (each counted as its own session)"
        )
    if counts["n_copies"]:
        parts.append(
            f"{_studies(counts['n_copies'])} the same exam stored twice (same series; counted once)"
        )
    if counts["n_fragments"]:
        parts.append(
            f"{_studies(counts['n_fragments'])} a fragment of a few images beside an exam "
            "(counted with that exam)"
        )
    if counts["n_same_exam"]:
        parts.append(
            f"{_studies(counts['n_same_exam'])} part of one exam split into several studies "
            "(counted once)"
        )
    plural = "day holds" if counts["n_days"] == 1 else "days hold"
    note = (
        f"{counts['n_days']} patient-{plural} more than one DICOM study: " + "; ".join(parts) + ". "
        "The study_relation column marks them; visit_id groups the studies of one day."
    )
    return {**counts, "note": note}


def _z_coverage_share(frame: pd.DataFrame) -> None:
    """Fill ``z_coverage_share``: the head-foot span of a series over the widest of its exam.

    Compared within one exam (DICOM study, else subject and session) and one
    modality, among image series that are not localizers. A lung-kernel series of
    an abdominal CT that covers only the lung bases gets a small share (CPTAC
    C3L-00957 ``LUNG 3.0 B70f``), a full-coverage series 1.0. Empty without
    positions or when the widest span is zero.
    """
    low = cast("pd.Series", pd.to_numeric(col(frame, "z_min_mm"), errors="coerce"))
    high = cast("pd.Series", pd.to_numeric(col(frame, "z_max_mm"), errors="coerce"))
    span = high - low
    usable = (
        (col(frame, "object_kind") == "image")
        & (col(frame, "is_localizer").astype(str) != "True")
        & span.notna()
    )
    exam = np.where(
        col(frame, "study_uid").astype(str) != "",
        col(frame, "study_uid").astype(str),
        col(frame, "subject_id").astype(str) + "|" + col(frame, "session_id").astype(str),
    )
    keys = pd.DataFrame({"exam": exam, "modality": col(frame, "modality").astype(str)})
    widest = span.where(usable).groupby([keys["exam"], keys["modality"]]).transform("max")
    share = (span / widest).where(usable & (widest > 0)).round(2)
    frame["z_coverage_share"] = share.astype(object).where(share.notna(), "")


def _label_timeline(sessions: pd.DataFrame) -> pd.DataFrame:
    """Order and day offsets read from session labels, for subjects without any date.

    A subject qualifies when none of its sessions has a date and every label
    names a time (:func:`session_label_time`). Its sessions are ordered by that
    time; ``days_since_first_session`` is filled only when the labels give a
    unit (weeks x 7, months x 30.44, years x 365.25 days, rounded to whole
    days), and ``days_basis`` says it comes from the label (``label_weeks`` ...).

    Returns:
        ``_label_order``, ``_label_days`` and ``_label_basis`` per session row of
        *sessions* (NaN / empty where the labels are not used).
    """
    times = [session_label_time(str(label)) for label in col(sessions, "session_id")]
    out = pd.DataFrame(
        {
            "_label_order": [t.order if t else np.nan for t in times],
            "_label_repeat": [t.repeat if t else 0 for t in times],
            "_label_amount": [t.amount if t and t.amount is not None else np.nan for t in times],
            "_label_unit": [t.unit if t else "" for t in times],
            "_parsed": [t is not None for t in times],
        },
        index=sessions.index,
    )
    out["_label_days"] = np.nan
    out["_label_basis"] = ""
    for _, members in sessions.groupby("subject_id", sort=False).groups.items():
        index = pd.Index(members)
        part = out.loc[index]
        no_dates = bool(sessions.loc[index, "session_when"].isna().all())
        if not no_dates or not bool(part["_parsed"].all()):
            out.loc[index, ["_label_order", "_label_repeat"]] = [np.nan, 0]
            continue
        units = {str(unit) for unit in part["_label_unit"] if unit}
        timed = bool(part["_label_amount"].notna().all())
        if timed and units:
            # Offsets with units: order and days by the offset in days.
            days = part["_label_amount"] * part["_label_unit"].map(LABEL_UNIT_DAYS).fillna(0.0)
            days = days - days.min()
            out.loc[index, "_label_order"] = days
            out.loc[index, "_label_days"] = days.round()
            basis = f"label_{next(iter(units))}s" if len(units) == 1 else "label_mixed_units"
            out.loc[index, "_label_basis"] = basis
        elif units:
            # Units mixed with order-only labels: no common scale, keep label order.
            out.loc[index, ["_label_order", "_label_repeat"]] = [np.nan, 0]
    return out


def _early_timeline(days: pd.Series) -> bool:
    """Whether one subject's dates form a shifted timeline: 2+ distinct, all early, close."""
    distinct = days.dropna().drop_duplicates()
    if len(distinct) < 2 or not bool((distinct.dt.year <= _SHIFTED_DATASET_YEAR).all()):
        return False
    return (distinct.max() - distinct.min()).days / 365.25 <= _MAX_TIMELINE_YEARS


def _resolve_early_dates(frame: pd.DataFrame) -> None:
    """Keep dates up to 1925 that belong to a shifted timeline; drop lone ones.

    Date-shifting anonymisers (CTP ``DateShift``, offsets of decades) move real
    visits into the 1910s, keeping their intervals. A lone early date, however,
    is far more often a placeholder than a shifted visit, and it carries no
    interval. An early date is kept when its subject has at least two distinct
    dates, all in 1930 or before and at most 30 years apart, so the intervals
    between them are plausible; or when the dataset is shifted as a whole (every
    dated series lies in 1930 or before) and at least one subject shows such a
    timeline. Otherwise it is cleared with a ``placeholder date`` note, and a
    DICOM session keyed by that date falls back to its StudyInstanceUID.
    (openneuro-ds003688: BIDS ``acq_time`` around 1900 with one imaging visit
    per subject, so no timeline anywhere: undated, as before.)
    """
    when = pd.to_datetime(col(frame, "_date"), errors="coerce")
    if not bool((when.dt.year <= _EARLY_YEAR).any()):
        return
    dated = when.notna()
    groups = frame[dated].groupby("subject_id", sort=False).groups
    timelines = {
        subject: _early_timeline(cast("pd.Series", when.loc[pd.Index(members)]))
        for subject, members in groups.items()
    }
    shifted_dataset = bool(
        (cast("pd.Series", when[dated]).dt.year <= _SHIFTED_DATASET_YEAR).all()
    ) and any(timelines.values())
    if shifted_dataset:
        return
    for subject, members in groups.items():
        index = pd.Index(members)
        days = when.loc[index]
        early = index[(days.dt.year <= _EARLY_YEAR).to_numpy()]
        if early.empty or timelines[subject]:
            continue
        for position in early:
            old = str(frame.at[position, "_date"])
            frame.at[position, "_date"] = ""
            if (
                frame.at[position, "input_kind"] == "dicom"
                and frame.at[position, "session_id"] == old
            ):
                frame.at[position, "session_id"] = frame.at[position, "study_uid"]
        _add_note(
            frame,
            pd.Series(frame.index.isin(early), index=frame.index),
            f"placeholder date {days.loc[early].min().date()!s} ignored (a lone date before "
            f"{_EARLY_YEAR + 1}, not part of a shifted timeline)",
        )


def _assign_sessions(frame: pd.DataFrame) -> None:
    """Fill session_date, session_index, days_since_first_session and days_basis in place.

    A session is one exam: for DICOM a study, with the studies of one subject and
    date merged unless :func:`_split_same_date_studies` kept them apart (fallback
    without a date: the StudyInstanceUID); for BIDS and plain folders the session
    label. Sessions are
    numbered by date when every session of the subject has one. A subject
    without any date whose labels name a time (``week-012``, ``month-06``,
    ``baseline`` / ``followup1``) is numbered by that time, and given day
    offsets when the labels carry a unit (``days_basis`` ``label_weeks`` ...;
    see :func:`_label_timeline`). Otherwise sessions follow label order. Day
    differences are computed by pandas.
    """
    labelled = frame.groupby("subject_id")["session_id"].transform(_any_label)
    frame.loc[~labelled, "session_id"] = "1"
    orphans = col(frame, "session_id") == ""
    # BIDS: a subject-level file (sub-01/anat/ next to sub-01/ses-*/pet/) belongs
    # to the subject, not to one visit; it is never a visit of its own.
    subject_level = orphans & (col(frame, "input_kind") == "bids")
    _add_note(
        frame,
        subject_level,
        "subject-level BIDS file (no ses- folder while the subject has sessions): belongs "
        "to the subject, not to one visit",
    )
    _add_note(frame, orphans & ~subject_level, "not assigned to a session")

    dated = rows(frame, ~orphans).assign(
        _when=pd.to_datetime(col(frame, "_date"), errors="coerce"),
        # "~" sorts after every time, so a session without one comes last on its date.
        _time=col(frame, "acquisition_time").astype(str).replace("", "~"),
    )
    sessions = (
        dated.groupby(["subject_id", "session_id"], sort=False)
        .agg(
            session_when=("_when", "min"),
            n_dates=("_when", "nunique"),
            _first_time=("_time", "min"),
        )
        .reset_index()
    )
    if sessions.empty:
        return
    all_dated = sessions.groupby("subject_id")["session_when"].transform(_all_dated)
    sessions = sessions.join(_label_timeline(sessions))
    sessions["_label_key"] = natural_rank(col(sessions, "session_id"))
    # Label times first (NaN for subjects not timed by label sorts last within a
    # subject, but such a subject has no label times at all), then label order.
    by_label = sessions.sort_values(
        ["_label_order", "_label_repeat", "_label_key"], kind="stable", na_position="last"
    )
    # Sessions on one date (kept-apart studies) follow their scan times.
    by_date = by_label.sort_values(["session_when", "_first_time"], kind="stable")
    ordered = pd.concat(
        [
            rows(by_date, all_dated.loc[by_date.index]),
            rows(by_label, ~all_dated.loc[by_label.index]),
        ]
    )
    ordered["session_index"] = ordered.groupby("subject_id").cumcount() + 1
    first = ordered.groupby("subject_id")["session_when"].transform("min")
    from_dates = (col(ordered, "session_when") - first).dt.days
    ordered["days_since_first_session"] = from_dates.fillna(col(ordered, "_label_days"))
    ordered["days_basis"] = np.where(
        from_dates.notna(), "date", col(ordered, "_label_basis").astype(str)
    )
    ordered.loc[col(ordered, "days_since_first_session").isna(), "days_basis"] = ""
    ordered["session_date"] = col(ordered, "session_when").dt.strftime("%Y-%m-%d")

    merged = frame[["subject_id", "session_id"]].merge(
        ordered[
            [
                "subject_id",
                "session_id",
                "session_date",
                "session_index",
                "days_since_first_session",
                "days_basis",
                "n_dates",
            ]
        ],
        on=["subject_id", "session_id"],
        how="left",
    )
    merged.index = frame.index
    frame["session_date"] = col(merged, "session_date").fillna("")
    frame["session_index"] = col(merged, "session_index").astype("Int64")
    frame["days_since_first_session"] = col(merged, "days_since_first_session").astype("Int64")
    frame["days_basis"] = col(merged, "days_basis").fillna("")
    spread = col(merged, "n_dates").fillna(0) > 1
    _add_note(frame, spread, "session holds several dates; the earliest is used")


def build_series_index(dataset_dir: str | Path) -> IndexBuild:
    """Index a dataset folder: one row per DICOM series or NIfTI image.

    Args:
        dataset_dir: Folder holding DICOM, NIfTI (+JSON sidecars), BIDS, or a mix.

    Returns:
        An :class:`IndexBuild` with the series table and the recorded problems.

    Raises:
        NotADirectoryError: If *dataset_dir* is not a folder.
    """
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"dataset folder not found: {root}")
    found = _walk(root)
    problems = found.problems
    if found.derived:
        example = found.derived[0].relative_to(root).as_posix()
        problems.append(
            Problem(
                "medmcp_derivatives_skipped",
                str(root),
                f"{len(found.derived)} file(s) or folder(s) MedMCP tools wrote beside their "
                f"sources (masks, label maps, registered images, their sidecars; e.g. "
                f"{example}); not indexed as scans",
            )
        )

    dataset = root.name
    description = root / "dataset_description.json"
    if description in found.json_files:
        named = (_load_sidecar(description, problems) or {}).get("Name")
        if isinstance(named, str) and named.strip():
            dataset = named.strip()

    records = _index_dicom(dataset, root, found.dicom, problems)
    sidecars = _Sidecars(root, set(found.json_files), problems)
    tables = _load_tables(found.tsv_files, problems)
    layout = read_layout(found.nifti, _strip_nifti_suffix)
    followups = followup_subjects(root, found.nifti)
    records.extend(
        _nifti_row(dataset, root, path, sidecars, tables, problems, layout, followups)
        for path in found.nifti
    )

    # Sidecars whose image is missing: a BIDS-named JSON with no sibling data file
    # that describes no image by inheritance either. Below derivatives/ a JSON is
    # often a result of its own (MRIQC image quality metrics), not a sidecar.
    for path in found.json_files:
        stem = path.name[:-5]
        if (
            not stem.startswith("sub-")
            or stem.endswith(("_scans", "_sessions"))
            or path in sidecars.used
            or any(part.lower() in _DERIVED_DIRS for part in path.relative_to(root).parts[:-1])
        ):
            continue
        siblings = [other for other in path.parent.glob(f"{stem}.*") if other != path]
        if not siblings:
            problems.append(Problem("sidecar_without_image", str(path), "no image next to it"))

    frame = pd.DataFrame(records, columns=pd.Index([*INDEX_COLUMNS, *_PRIVATE_COLUMNS])).fillna("")
    stacks = mask_slice_stacks(found.pictures)
    for folder, n_slices in sorted(stacks.items()):
        kind = sorted(
            {path.suffix.lower()[1:].upper() for path in found.pictures if path.parent == folder}
        )
        problems.append(
            Problem(
                "mask_slice_stack",
                str(folder),
                f"mask stored as {n_slices} {'/'.join(kind)} slices; not indexed as a series "
                "(no geometry in the pictures)",
            )
        )
        if not frame.empty:
            beside = np.array([Path(str(path)).parent == folder.parent for path in frame["path"]])
            _add_note(
                frame,
                pd.Series(beside, index=frame.index),
                f"mask for this case as a picture slice stack in '{folder.name}/' ({n_slices} "
                "slices)",
            )
    if not frame.empty:
        _split_shared_patient_ids(frame)
        _note_split_patient_ids(frame)
        _assign_collections(frame)
        _resolve_early_dates(frame)
        _split_same_date_studies(frame)
        _assign_sessions(frame)
        # The visit: the day for DICOM exams sharing one, the session elsewhere.
        unset = col(frame, "visit_id") == ""
        frame.loc[unset, "visit_id"] = col(frame, "session_id")[unset]
        _z_coverage_share(frame)
        assign_laterality(frame)
        for index, conflict in col(frame, "laterality_conflict").astype(str).items():
            if conflict:
                _add_note(
                    frame,
                    pd.Series(frame.index == index, index=frame.index),
                    f"side conflict: {conflict}; check the side before using it",
                )
        with_images = {
            (str(subject), str(session))
            for subject, session in zip(
                col(frame, "subject_id"), col(frame, "session_id"), strict=True
            )
        }
        for folder in found.session_dirs:
            if (folder.parent.name, folder.name) not in with_images:
                problems.append(
                    Problem("session_without_images", str(folder), "session folder has no image")
                )
        frame["_series_sort"] = pd.to_numeric(col(frame, "series_number"), errors="coerce")
        frame["_subject_key"] = natural_rank(col(frame, "subject_id"))
        frame = frame.sort_values(
            ["_subject_key", "session_index", "_series_sort", "path"], kind="stable"
        ).reset_index(drop=True)
    else:
        frame["session_index"] = col(frame, "session_index").astype("Int64")
    newest = datetime.fromtimestamp(found.newest, tz=UTC).isoformat(timespec="seconds")
    index = cast("pd.DataFrame", frame[list(INDEX_COLUMNS)]).copy()
    tables = inventory_tables(found.tables, root)
    # participants.tsv / *_sessions.tsv with interval columns (months_time1_time2).
    visit_tables = [
        info
        for path in sorted(found.tsv_files)[:MAX_SUMMARY_TABLES]
        if is_bids_visit_table(path) and (info := describe_visit_table(path, root)) is not None
    ]
    tables[:0] = visit_tables
    key_values: dict[str, list[dict[str, str]]] = {}
    for name, records in collect_key_values(found.key_values, root).items():
        csv_name = key_value_csv_name(name)
        key_values[csv_name] = records
        tables.append(describe_key_values(name, records, csv_name))
    # JSON clinical tables (a list of per-case records). Sidecars
    # (BIDS names, or an image of the same stem next to it) are never tables.
    for path in sorted(found.json_files):
        if path.name.startswith("sub-") or path in sidecars.used or len(tables) >= MAX_TABLES:
            continue
        if any(other != path for other in path.parent.glob(f"{glob.escape(path.stem)}.*")):
            continue
        json_records = read_json_records(path)
        if json_records is None:
            continue
        csv_name = json_table_csv_name(path, root)
        key_values[csv_name] = json_records
        tables.append(describe_json_records(path, root, json_records, csv_name))
    for archive in found.archives:
        problems.append(
            Problem("archive_not_indexed", str(archive), "archive not opened: extract it first")
        )
    if index.empty and found.tables and not found.archives:
        problems.append(
            Problem("no_images", str(root), f"only {len(found.tables)} table(s), no images")
        )
    archives = [str(path) for path in found.archives]
    return IndexBuild(
        index,
        problems,
        newest,
        found.n_files,
        tables,
        len(found.tables) + len(key_values) + len(visit_tables),
        archives,
        key_values,
    )


def collection_breakdown(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Subjects, sessions and series per collection; empty for a single-branch folder."""
    breakdown: dict[str, dict[str, int]] = {}
    names = sorted({str(name) for name in col(frame, "collection") if str(name)}, key=natural_key)
    for name in names:
        part = rows(frame, col(frame, "collection") == name)
        sessions = rows(part, col(part, "session_id") != "").drop_duplicates(
            subset=["subject_id", "session_id"]
        )
        per_subject = sessions.groupby("subject_id").size()
        breakdown[name] = {
            "n_subjects": int(col(part, "subject_id").nunique()),
            "n_sessions": len(sessions),
            "n_series": len(part),
            "max_sessions_per_subject": int(per_subject.max()) if len(per_subject) else 0,
        }
    return breakdown


def _counts(series: pd.Series) -> dict[str, int]:
    """Value counts as a plain ``{value: n}`` dict, most frequent first."""
    return {str(key): int(value) for key, value in series.value_counts().items()}


#: Longest ``description`` written into the summary; the MedMCP core quotes at most
#: 400 characters of it into the prompt.
MAX_DESCRIPTION_CHARS: Final = 400
#: How many modalities and sequences the description names before "+n more".
_DESCRIPTION_TOP: Final = 6
#: A label quoted into the description as it is. Modality comes straight from a
#: header, so anything else (brackets, quotes, control characters, long text) is
#: counted as "other" instead of being quoted into a prompt.
_SAFE_LABEL_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9+_.-]{0,23}")


def _label_counts(counts: dict[str, int], top: int) -> str:
    """``"T1 54, FLAIR 18, +3 more"`` from ``{label: n}`` (most frequent first)."""
    safe: Counter[str] = Counter()
    for label, n in counts.items():
        safe[label if _SAFE_LABEL_RE.fullmatch(label) else "other"] += n
    ranked = safe.most_common()
    parts = [f"{label} {n}" for label, n in ranked[:top]]
    if len(ranked) > top:
        parts.append(f"+{len(ranked) - top} more")
    return ", ".join(parts)


def summary_description(summary: dict[str, Any]) -> str:
    """One line saying what an indexed folder holds, built from the summary's counts.

    The MedMCP core quotes it to the assistant when a chat names the folder (the
    ``dataset_index`` declaration in the image label). It names counts and the
    index's own labels only, never a folder, file or patient name, and stays on
    one line within :data:`MAX_DESCRIPTION_CHARS`.
    """

    def plural(n: int, word: str) -> str:
        return f"{n} {word}" if n == 1 else f"{n} {word}s"

    n_series = int(summary.get("n_series", 0))
    tables = int(summary.get("n_tables", 0))
    archives = int(summary.get("n_archives", 0))
    extras = [plural(tables, "table")] if tables else []
    if archives:
        extras.append(f"{plural(archives, 'archive')} not opened")
    if not n_series:
        text = "No image series" + (f"; {', '.join(extras)}" if extras else "")
        return text[:MAX_DESCRIPTION_CHARS]
    head = (
        f"{plural(int(summary.get('n_subjects', 0)), 'subject')}, "
        f"{plural(int(summary.get('n_sessions', 0)), 'session')}, "
        f"{n_series} series"
    )
    collections = cast("dict[str, Any]", summary.get("collections") or {})
    if collections:
        head += f" in {len(collections)} collections"
    text = head
    for top in range(_DESCRIPTION_TOP, 0, -1):
        parts = [head]
        modalities = _label_counts(cast("dict[str, int]", summary.get("modalities") or {}), top)
        sequences = _label_counts(cast("dict[str, int]", summary.get("sequences") or {}), top)
        if modalities:
            parts.append(f"modalities: {modalities}")
        if sequences:
            parts.append(f"sequences: {sequences}")
        parts.extend(extras)
        text = "; ".join(parts)
        if len(text) <= MAX_DESCRIPTION_CHARS:
            return text
    return text[:MAX_DESCRIPTION_CHARS]


def _no_images_note(build: IndexBuild) -> str:
    """Why a folder gave no series: archives to extract, or tables only; '' otherwise."""
    if len(build.frame):
        return (
            f"{len(build.archives)} archive(s) were not opened; images inside them are not "
            "indexed (extract them first)."
            if build.archives
            else ""
        )
    if build.archives:
        names = ", ".join(Path(path).name for path in build.archives[:3])
        more = f" and {len(build.archives) - 3} more" if len(build.archives) > 3 else ""
        return (
            f"No images found, but {len(build.archives)} archive(s) ({names}{more}): they are "
            "not indexed; extract them first, then index the extracted folder."
        )
    if build.n_tables_found:
        return (
            f"No images found: the folder holds only tables ({build.n_tables_found}), "
            "listed in 'tables'."
        )
    return "No DICOM, NIfTI, MetaImage or NRRD image found in this folder."


def stack_version() -> str:
    """Installed version of this stack, recorded with every index."""
    try:
        return version("medmcp-cohort")
    except PackageNotFoundError:
        return "unknown"


def summarise_index(
    build: IndexBuild, dataset_dir: str | Path, index_path: str | Path
) -> dict[str, Any]:
    """Condense an index into the compact summary stored as ``dataset_summary.json``.

    The keys are a stable contract: the MedMCP core reads this file to tell the
    model what a folder contains. All counts come from pandas.

    Args:
        build: The outcome of :func:`build_series_index`.
        dataset_dir: The indexed folder.
        index_path: Where ``series_index.csv`` was written.

    Returns:
        A JSON-serialisable dict (see the README for the key list).
    """
    frame = build.frame
    sessions = rows(frame, col(frame, "session_id") != "").drop_duplicates(
        subset=["subject_id", "session_id"]
    )
    dated = rows(sessions, col(sessions, "session_date") != "")
    per_subject = sessions.groupby("subject_id").size()
    known = col(frame, "sequence") != "unknown"
    collections = collection_breakdown(frame)
    collections_note = (
        f"This folder holds {len(collections)} separate collections "
        f"({', '.join(collections)}); totals across them are rarely what is asked. Subject "
        "ids carry the collection as a prefix, so equally named subjects of different "
        "collections are counted as different people."
        if collections
        else ""
    )
    problem_counts = Counter(problem.kind for problem in build.problems)
    examples: dict[str, list[str]] = {}
    for problem in build.problems:
        bucket = examples.setdefault(problem.kind, [])
        if len(bucket) < 3:
            bucket.append(problem.path)
    summary: dict[str, Any] = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "tool": "medmcp-cohort index_dataset",
        "tool_version": stack_version(),
        # What later calls compare to notice an index older than the rules or the folder.
        "engine": engine_id(),
        "fingerprint": index_fingerprint(Path(dataset_dir).resolve(), Path(index_path).parent),
        "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "dataset": str(col(frame, "dataset").iloc[0]) if len(frame) else Path(dataset_dir).name,
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "index_path": str(index_path),
        "newest_mtime": build.newest_mtime,
        "n_files_seen": build.n_files,
        "n_subjects": int(col(frame, "subject_id").nunique()),
        "n_sessions": len(sessions),
        "n_series": len(frame),
        "sessions_per_subject": (
            {
                "min": int(per_subject.min()),
                "median": float(per_subject.median()),
                "max": int(per_subject.max()),
            }
            if len(per_subject)
            else {}
        ),
        "n_subjects_with_2plus_sessions": int((per_subject >= 2).sum()),
        "same_day_studies": same_day_studies(frame),
        "input_kinds": _counts(col(frame, "input_kind")),
        "modalities": _counts(col(frame, "modality").replace("", "unknown")),
        "sequences": _counts(col(frame, "sequence")),
        "planes": _counts(col(frame, "plane")),
        "contrast": _counts(col(frame, "contrast")),
        "date_coverage": f"{len(dated)} sessions with a usable date / {len(sessions)} sessions",
        "n_sessions_with_date": len(dated),
        "first_session_date": str(col(dated, "session_date").min()) if len(dated) else None,
        "last_session_date": str(col(dated, "session_date").max()) if len(dated) else None,
        "n_unknown_sequence": int((~known).sum()),
        "n_low_confidence_sequence": int(
            (known & (col(frame, "sequence_confidence") == "low")).sum()
        ),
        "n_unknown_plane": int((col(frame, "plane") == "unknown").sum()),
        "n_unknown_contrast": int((col(frame, "contrast") == "unknown").sum()),
        "n_localizer": int((col(frame, "is_localizer") == True).sum()),  # noqa: E712  # object column
        "n_derived": int((col(frame, "is_derived") == True).sum()),  # noqa: E712  # object column
        "object_kinds": _counts(col(frame, "object_kind")),
        "collections": collections,
        "collections_note": collections_note,
        "n_tables": build.n_tables_found,
        # Tables with date or time columns first: those are the ones asked about.
        "tables": [
            table.as_summary()
            for table in sorted(
                build.tables, key=lambda table: not (table.date_columns or table.time_columns)
            )[:MAX_SUMMARY_TABLES]
        ],
        "n_archives": len(build.archives),
        "archives": build.archives[:MAX_SUMMARY_TABLES],
        "no_images_note": _no_images_note(build),
        "n_series_with_problems": int((col(frame, "problems") != "").sum()),
        "n_problems": len(build.problems),
        "problems": dict(problem_counts.most_common()),
        "problem_examples": examples,
    }
    # The one line the MedMCP core quotes when a chat names this folder.
    summary["description"] = summary_description(summary)
    return summary
