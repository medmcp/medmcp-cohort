"""Which side of the body a series shows: header, name and geometry.

The index writes one ``laterality`` per series (``left``, ``right``, ``both
sides`` or ``unknown``) with its evidence. The image geometry decides when there
is one: the patient-x extent of the volume against the body midline, taken as
x = 0 (the scanner centre line, where the table holds the patient) unless the
widest image of the exam is clearly off-centre. DICOM (0020,0060) Laterality,
(0020,0062) ImageLaterality, FrameLaterality and side words in the description
are evidence too; where they and the geometry disagree, ``laterality_conflict``
says so (ACRIN-Contralateral-Breast-MR 721: four "LEFT/T2_" stations, two of them
on the patient's right).

Patient x follows DICOM (LPS): +x is the patient's left.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
import pandas as pd

LEFT: Final = "left"
RIGHT: Final = "right"
BOTH: Final = "both sides"
UNKNOWN: Final = "unknown"

#: A volume reaching less than this far over the midline still lies on one side.
MIDLINE_MARGIN_MM: Final = 20.0
#: The widest image of an exam must be at least this wide to place the midline.
_REFERENCE_MIN_WIDTH_MM: Final = 200.0
#: ...and centred further than this from x = 0 to move the midline off x = 0.
_OFF_CENTRE_MM: Final = 50.0

_HEADER_SIDES: Final = {"L": LEFT, "R": RIGHT, "B": BOTH}

# Side words. Short forms only as whole words (RT, LT); "left"/"right" also glued
# to the next word ("T2 LEFTbreast"), never inside another word ("bright").
_LEFT_WORD = re.compile(r"(?<![a-z])(?:left|lt(?![a-z])|links|linke[nrsm]?(?![a-z])|lks(?![a-z]))")
_RIGHT_WORD = re.compile(
    r"(?<![a-z])(?:right|rt(?![a-z])|rechts|rechte[nrsm]?(?![a-z])|rts(?![a-z]))"
)
_BOTH_WORD = re.compile(r"(?<![a-z])(?:bilat\w*|both|beidseit\w*|bds(?![a-z]))")
_HEMI = re.compile(r"(?:^|_)hemi-([LR])(?:_|$)", re.I)


def header_side(values: dict[str, Any]) -> tuple[str, str]:
    """The side the DICOM header names, as ``(side, evidence)``; ``("", "")`` without one.

    Args:
        values: ``ImageLaterality``, ``Laterality`` and ``FrameLaterality`` as read
            (missing keys and ``U``, unpaired, are ignored).
    """
    for key in ("ImageLaterality", "FrameLaterality", "Laterality"):
        raw = str(values.get(key) or "").strip().upper()
        if raw in _HEADER_SIDES:
            return _HEADER_SIDES[raw], f"{key} {raw}"
    return "", ""


def name_side(*texts: str) -> tuple[str, str]:
    """The side named in a description / protocol / file name, as ``(side, word)``.

    Both a left and a right word (or a bilateral word) give ``both sides``.
    """
    found: dict[str, str] = {}
    for text in texts:
        if not text:
            continue
        hemi = _HEMI.search(text)
        if hemi is not None:
            found.setdefault(LEFT if hemi.group(1).upper() == "L" else RIGHT, hemi.group(0))
        lowered = re.sub(r"[_\-/]+", " ", text.lower())
        for side, pattern in ((LEFT, _LEFT_WORD), (RIGHT, _RIGHT_WORD), (BOTH, _BOTH_WORD)):
            match = pattern.search(lowered)
            if match is not None:
                found.setdefault(side, match.group(0))
    if not found:
        return "", ""
    if BOTH in found or (LEFT in found and RIGHT in found):
        return BOTH, "/".join(found.values())
    side, word = next(iter(found.items()))
    return side, word


def geometry_side(x_min: float, x_max: float, midline: float = 0.0) -> str:
    """``left``, ``right`` or ``both sides`` from the patient-x extent (LPS, mm)."""
    left_part = max(0.0, x_max - midline)
    right_part = max(0.0, midline - x_min)
    if left_part > MIDLINE_MARGIN_MM and right_part > MIDLINE_MARGIN_MM:
        return BOTH
    if left_part > MIDLINE_MARGIN_MM:
        return LEFT
    if right_part > MIDLINE_MARGIN_MM:
        return RIGHT
    return UNKNOWN


def _mm(value: float) -> str:
    return f"{value:+.0f}"


def _extent_text(x_min: float, x_max: float) -> str:
    return f"x {_mm(x_min)}..{_mm(x_max)} mm"


def _midlines(frame: pd.DataFrame, low: pd.Series, high: pd.Series) -> pd.Series:
    """The midline per row: x = 0, or the centre of a wide, clearly off-centre exam image."""
    exam = np.where(
        frame["study_uid"].astype(str) != "",
        frame["study_uid"].astype(str),
        frame["subject_id"].astype(str) + "|" + frame["session_id"].astype(str),
    )
    width = (high - low).where(frame["object_kind"].astype(str) == "image")
    midline = pd.Series(0.0, index=frame.index)
    for key in pd.unique(exam):
        members = exam == key
        widths = width[members].dropna()
        if widths.empty or float(widths.max()) < _REFERENCE_MIN_WIDTH_MM:
            continue
        widest = widths.idxmax()
        centre = (float(low[widest]) + float(high[widest])) / 2.0
        if abs(centre) > _OFF_CENTRE_MM:
            midline[members] = centre
    return midline


def assign_laterality(frame: pd.DataFrame) -> None:
    """Fill ``laterality``, ``laterality_evidence`` and ``laterality_conflict`` in place.

    Reads ``x_min_mm`` / ``x_max_mm``, ``_header_laterality`` (``side|evidence``),
    and for images ``series_description``, ``protocol_name``, ``name_text`` and the
    file name of non-DICOM inputs.
    """
    low = pd.Series(pd.to_numeric(frame["x_min_mm"], errors="coerce"), index=frame.index)
    high = pd.Series(pd.to_numeric(frame["x_max_mm"], errors="coerce"), index=frame.index)
    midlines = _midlines(frame, low, high)
    sides: list[str] = []
    evidence: list[str] = []
    conflicts: list[str] = []
    for position, index in enumerate(frame.index):
        header, header_why = (str(frame.at[index, "_header_laterality"]) + "|").split("|")[:2]
        named, word = "", ""
        if str(frame.at[index, "object_kind"]) == "image":
            # Masks and RT objects are named after structures ("RT Struct").
            named, word = name_side(
                str(frame.at[index, "series_description"]),
                str(frame.at[index, "protocol_name"]),
                str(frame.at[index, "name_text"]),
                ""
                if str(frame.at[index, "input_kind"]) == "dicom"
                else str(frame.at[index, "path"]).rsplit("/", 1)[-1],
            )
        geometry = UNKNOWN
        parts: list[str] = []
        x_min, x_max = low.iloc[position], high.iloc[position]
        if pd.notna(x_min) and pd.notna(x_max):
            midline = float(midlines.iloc[position])
            geometry = geometry_side(float(x_min), float(x_max), midline)
            where = "x = 0" if midline == 0.0 else f"exam midline x {_mm(midline)}"
            parts.append(f"geometry {_extent_text(float(x_min), float(x_max))} (midline {where})")
        if header:
            parts.append(f"header {header_why}")
        if named:
            parts.append(f"name '{word.upper()}'")
        side = geometry if geometry != UNKNOWN else (header or named or UNKNOWN)
        conflict = ""
        if geometry != UNKNOWN:
            claims = (
                (header, f"the header ({header_why})"),
                (named, f"the name ('{word.upper()}')"),
            )
            for claimed, source in claims:
                if claimed and claimed != geometry:
                    conflict = (
                        f"{source} says {claimed}, the image lies on "
                        + ("both sides" if geometry == BOTH else f"the patient's {geometry}")
                        + f" ({_extent_text(float(x_min), float(x_max))})"
                    )
                    break
        sides.append(side)
        evidence.append("; ".join(parts))
        conflicts.append(conflict)
    frame["laterality"] = sides
    frame["laterality_evidence"] = evidence
    frame["laterality_conflict"] = conflicts


def combined_side(rows: Sequence[Mapping[str, Any]]) -> str:
    """The side a set of parts covers together (stations side by side), or empty.

    ``both sides`` when one part lies left and another right, or one covers both.
    """
    sides = {str(row.get("laterality", "") or "") for row in rows}
    if BOTH in sides or {LEFT, RIGHT} <= sides:
        return BOTH
    known = sides & {LEFT, RIGHT}
    return next(iter(known)) if len(known) == 1 and sides <= {LEFT, RIGHT} else ""
