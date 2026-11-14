"""Subject-sessions that are not sessions of their own for a cross-sectional pick.

Two kinds, both found from the series index alone:

- **No cross-sectional imaging**: every series of the session is a radiograph or
  another projection / non-image object (CR, DX, MG …). An MR or CT role cannot be
  "missing" there; the session simply has no such imaging.
- **Repository copies**: every image series of the session is one acquisition
  that is also stored in another session of the index, such as the dcm2niix
  ``Ref/`` NIfTI output next to the ``In/`` DICOM it was converted from, or one
  study exported twice. The copy counts once, under the session that holds the
  original (DICOM first).

A series is a copy of another when both carry the same SeriesInstanceUID, or
when they agree on what ``check_dataset`` and ``review_selection`` use to call a
series "stored twice" within one session (series number, acquisition time and
geometry) across sessions too: modality, series number, description, plane,
slice thickness, in-plane voxel size and matrix, with acquisition times at most
:data:`COPY_TIME_S` apart (a converter may round or take another slice's time).
The slice count and stack centre are not compared: DICOM counts instances and
NIfTI slices, and converters move the origin. Guards against chance matches:
both rows need an acquisition time that is not ``00:00:00`` (a blanked time),
the session dates must agree when both are known, the header PatientIDs must
agree when both are known, sessions of one subject are visits (never copies of
each other), and a session matched by time alone needs at least
:data:`MIN_TIMED_MATCHES` such series (one protocol at the same time of day on
two subjects happens; ds003999 has it).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, cast

import pandas as pd

from medmcp_cohort.engine.dataset_index import natural_key

Unit = tuple[str, str, str]

#: Modalities without cross-sectional images (radiographs, documents, reports).
NON_CROSS_SECTIONAL_MODALITIES: Final = frozenset(
    {"CR", "DX", "DR", "MG", "RF", "XA", "IO", "PX", "US", "ES", "XC", "GM", "SM"}
    | {"OT", "SR", "PR", "KO", "DOC", "REG", "RTPLAN", "RTRECORD"}
)
#: Sequence label the index gives to radiographs.
PROJECTION_SEQUENCE: Final = "XR"
#: Acquisition times of one series stored twice differ by at most this (seconds).
COPY_TIME_S: Final = 60.0
#: The same between a DICOM series and its conversion, which may carry the time of
#: another volume of a long (fMRI, DTI) series.
CONVERTED_TIME_S: Final = 15 * 60.0
#: Series matched by time (not by UID) a copy session needs: one protocol run at
#: the same time of day on two subjects is chance, two in a row are not.
MIN_TIMED_MATCHES: Final = 2
_BLANK_TIME: Final = "00:00:00"


def unit_of(row: Mapping[str, object]) -> Unit:
    """``(collection, subject_id, session_id)`` of an index row."""
    return (
        str(row.get("collection", "")),
        str(row.get("subject_id", "")),
        str(row.get("session_id", "")),
    )


def _text(row: Mapping[str, object], key: str) -> str:
    value = row.get(key, "")
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value).strip()


def _cross_sectional(row: Mapping[str, object]) -> bool:
    if _text(row, "sequence") == PROJECTION_SEQUENCE:
        return False
    return _text(row, "modality").upper() not in NON_CROSS_SECTIONAL_MODALITIES


def no_cross_sectional_units(frame: pd.DataFrame) -> set[Unit]:
    """Subject-sessions of *frame* in which no series is cross-sectional imaging."""
    seen: dict[Unit, bool] = {}
    for row in frame.to_dict("records"):
        unit = unit_of(row)
        seen[unit] = seen.get(unit, False) or _cross_sectional(row)
    return {unit for unit, any_cross in seen.items() if not any_cross}


def _seconds(text: str) -> float | None:
    parts = text.split(":")
    if len(parts) != 3 or text.startswith(_BLANK_TIME):
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return None


def _rounded(row: Mapping[str, object], key: str, digits: int) -> str:
    try:
        return f"{round(float(_text(row, key)), digits):g}"
    except ValueError:
        return ""


def _name_key(row: Mapping[str, object]) -> tuple[str, str, str] | None:
    """Modality, series number and description; None when either is missing."""
    description = " ".join(_text(row, "series_description").lower().split())
    number = _rounded(row, "series_number", 3)
    if not description or not number:
        return None
    return (_text(row, "modality").upper(), number, description)


def _geometry(row: Mapping[str, object]) -> tuple[str, ...]:
    return (
        _text(row, "plane"),
        _rounded(row, "slice_thickness_mm", 1),
        _rounded(row, "voxel_x_mm", 2),
        _rounded(row, "voxel_y_mm", 2),
    )


def _agree(a: Mapping[str, object], b: Mapping[str, object], key: str) -> bool:
    first, second = _text(a, key), _text(b, key)
    return not first or not second or first == second


def _time_of(row: Mapping[str, object]) -> float | None:
    return _seconds(_text(row, "acquisition_time"))


def _same_acquisition(a: Mapping[str, object], b: Mapping[str, object]) -> bool | None:
    """True / False for two rows of one name key; None when *a* has no time to compare.

    One side converted (DICOM vs NIfTI) may carry another volume's time, up to
    :data:`CONVERTED_TIME_S` apart; two copies in one format :data:`COPY_TIME_S`.
    """
    if (_text(a, "collection"), _text(a, "subject_id")) == (
        _text(b, "collection"),
        _text(b, "subject_id"),
    ):
        return False  # another session of the same subject is a visit, not a copy
    if not (_agree(a, b, "session_date") and _agree(a, b, "header_patient_id")):
        return False
    time_a, time_b = _time_of(a), _time_of(b)
    if time_a is None:
        return None
    if time_b is None or _geometry(a) != _geometry(b):
        return False
    converted = (_text(a, "input_kind") == "dicom") != (_text(b, "input_kind") == "dicom")
    return abs(time_a - time_b) <= (CONVERTED_TIME_S if converted else COPY_TIME_S)


def _original_first(item: tuple[Unit, list[dict[str, object]]]) -> tuple[object, ...]:
    """Sessions most likely to hold the original come first: DICOM, then the larger."""
    unit, records = item
    n_dicom = sum(_text(r, "input_kind") == "dicom" for r in records)
    return (-n_dicom, -len(records), [natural_key(part) for part in unit])


def repository_copies(frame: pd.DataFrame) -> dict[Unit, list[Unit]]:
    """Subject-sessions whose every image series is stored in other sessions too.

    Args:
        frame: Index rows (any subset; only sessions within it are compared).

    Returns:
        ``{copy session: [sessions holding the originals]}``. A session is only
        ever matched against sessions kept as originals, so of two sessions holding
        the same series one stays.
    """
    by_unit: dict[Unit, list[dict[str, object]]] = {}
    for row in cast("list[dict[str, object]]", frame.to_dict("records")):
        if _text(row, "object_kind") in ("image", ""):
            by_unit.setdefault(unit_of(row), []).append(row)
    kept: dict[tuple[str, str, str], list[tuple[Unit, dict[str, object]]]] = {}
    kept_uids: dict[str, Unit] = {}
    copies: dict[Unit, list[Unit]] = {}
    for unit, records in sorted(by_unit.items(), key=_original_first):
        partners: set[Unit] = set()
        n_timed = n_uid = 0
        for record in records:
            uid = _text(record, "series_uid")
            if uid and uid in kept_uids:
                partners.add(kept_uids[uid])
                n_uid += 1
                continue
            key = _name_key(record)
            verdicts = [
                (other, _same_acquisition(record, row))
                for other, row in (kept.get(key, []) if key is not None else [])
            ]
            twin = next((other for other, same in verdicts if same), None)
            if twin is None:
                # Without a time, the same name and number elsewhere must do.
                twin = next((other for other, same in verdicts if same is None), None)
            else:
                n_timed += 1
            if twin is None:
                partners.clear()
                break
            partners.add(twin)
        if partners and (n_uid or n_timed >= MIN_TIMED_MATCHES):
            copies[unit] = sorted(partners, key=lambda u: [natural_key(p) for p in u])
            continue
        for record in records:
            key = _name_key(record)
            if key is not None:
                kept.setdefault(key, []).append((unit, record))
            uid = _text(record, "series_uid")
            if uid:
                kept_uids.setdefault(uid, unit)
    return copies
