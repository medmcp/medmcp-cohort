"""Review and confirm a series selection before a multi-input roll-out.

``select_series`` writes every series that passes the criteria. A pipeline that
reads several inputs (a T1, a T1 with contrast, a FLAIR) needs exactly one series
per input and subject-session, and the core's roll-out skips a subject-session
where a role is absent or present twice. This module closes that gap with a
table a person reads and confirms:

1. :func:`build_review` takes the manifest and the roles and, per subject x
   session x role, picks one series by a fixed, named order of rules, or marks
   the row ``needs_decision`` (a tie, complementary series, a label conflict,
   a pick whose contrast cannot be confirmed), ``multiple_stations`` (series of
   different body stations, which are not alternatives), ``only_derived`` (the
   pick is a reformat or processed copy, because nothing else exists) or
   ``missing``. Every rule that decided is written out in words.
2. :func:`confirm_review` applies the person's overrides (a series, or
   ``exclude``), refuses while a ``needs_decision`` or ``multiple_stations`` row
   is unresolved, and writes
   a manifest with exactly one row per role per subject-session, in the shape
   the core's ``runs_from_selection`` reads, plus a provenance record with the
   hashes of every file the decision rests on.

Nothing here reads an image: everything comes from the series index columns.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import pandas as pd

from medmcp_cohort.engine.dataset_index import natural_key
from medmcp_cohort.engine.dataset_query import (
    PLANES,
    load_index,
    parse_requirement,
    split_alternatives,
)
from medmcp_cohort.engine.series_rules import normalise as normalise_text

#: Bump when a rule's meaning changes; recorded in every review and confirmation.
RULE_VERSION: Final = "2"

#: The rules, in their default order, with what each one does. The first two
#: narrow; identical_copies collapses; complementary_series and same_station stop
#: with a status for the person; the rest are quality preferences.
RULES: Final[dict[str, str]] = {
    "drop_localizers_derived": (
        "drop localizers and masks; drop derived or reformatted series unless every "
        "remaining candidate is one (then the row is only_derived)"
    ),
    "requested_plane": (
        "keep the plane the selection criteria asked for (the first listed plane that "
        "a candidate has)"
    ),
    "identical_copies": (
        "the same acquisition stored more than once (same series number, acquisition "
        "time and geometry, other series UID or description) counts once"
    ),
    "complementary_series": (
        "stop when candidates differ only in a phase-encoding direction (AP/PA/RL/LR) or "
        "b-value: they belong together, they are not alternatives"
    ),
    "same_station": (
        "stop when the candidates cover different stations along the body (z-extents "
        "overlap less than 80 % of the smaller one, e.g. C-, T- and L-spine): "
        "multiple_stations"
    ),
    "full_coverage": (
        "drop candidates covering less than 50 % of the largest through-plane extent "
        "(add-on, partial or needle-check series); a pick under 60 % is flagged"
    ),
    "prefer_3d": "prefer 3D acquisitions (MRAcquisitionType, else isotropic spacing) over 2D",
    "thinnest_slices": "prefer the thinnest slices",
    "highest_inplane_resolution": "prefer the smallest in-plane voxel area",
    "latest_series": (
        "prefer the latest series of the session (highest series number, else latest "
        "acquisition time)"
    ),
}
DEFAULT_RULE_ORDER: Final[tuple[str, ...]] = tuple(RULES)

Status = Literal["ok", "only_derived", "needs_decision", "multiple_stations", "missing"]
STATUSES: Final[tuple[Status, ...]] = (
    "ok",
    "only_derived",
    "needs_decision",
    "multiple_stations",
    "missing",
)
#: Statuses that ``confirm_selection`` refuses to pass without an override.
UNRESOLVED: Final[frozenset[str]] = frozenset({"needs_decision", "multiple_stations"})

#: Without z-extents, centres further apart than this are different regions.
REGION_DISTANCE_MM: Final = 50.0
#: Two series are one station when their z-extents overlap this share of the smaller.
STATION_OVERLAP: Final = 0.8
#: A candidate below this share of the largest through-plane extent is partial.
COVERAGE_SHARE: Final = 0.5
#: A pick below this share of the largest candidate's extent is flagged as partial.
PARTIAL_WARNING_SHARE: Final = 0.6
_COPY_CENTRE_MM = 2.0
_THICKNESS_DIGITS = 2
_AREA_DIGITS = 3
_ISOTROPIC_RATIO = 1.25
_ISOTROPIC_MAX_MM = 1.5
_MAX_LABELLED = 4
_CONTRAST_MARK = {"yes": "+contrast", "no": "-contrast"}
_OPPOSITE = {"yes": "no", "no": "yes"}
_COMPLEMENT_TOKENS = re.compile(
    r"(?<![a-z0-9])(?:ap|pa|rl|lr|si|is|rot|pe ?= ?[a-z]+|b ?\d{1,4}|b\d{1,4}s?)(?![a-z0-9])"
)
_VENOUS = re.compile(r"(?<![a-z])(?:mrv|venogra\w*|venous|tof ?v|pc ?v)(?![a-z])")
_ARTERIAL = re.compile(r"(?<![a-z0-9])(?:\d?d?tof|mra|cow|arterial)(?![a-z])")

REVIEW_COLUMNS: Final = (
    "collection",
    "subject_id",
    "session_id",
    "session_index",
    "role",
    "status",
    "only_derived",
    "chosen_series_number",
    "chosen_description",
    "chosen_path",
    "chosen_series_uid",
    "n_candidates",
    "reason",
    "alternatives",
)


# --------------------------------------------------------------------------- #
# Roles
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ReviewRole:
    """One input of the roll-out: which series it takes.

    Attributes:
        label: The canonical text, as the core's role parser reads it
            (``"T1+contrast"``, ``"T1-contrast"``, ``"T2@sagittal"``,
            ``"T2|STIR"`` for alternatives).
        given: The text the person wrote.
        sequence: Sequence label of the index (``T1``, ``FLAIR`` ...), or
            alternatives joined by ``|`` (``T2|STIR``), as the core reads it.
        contrast: ``"yes"``, ``"no"`` or None (any contrast state).
        plane: A plane, or empty for any plane.
        note: Why the label differs from what was written, or empty.
    """

    label: str
    given: str
    sequence: str
    contrast: str | None
    plane: str
    note: str = ""

    @property
    def sequences(self) -> tuple[str, ...]:
        """The index sequence labels that fill the role (several for alternatives)."""
        return tuple(self.sequence.split("|"))


def _role_label(sequence: str, contrast: str | None, plane: str) -> str:
    return sequence + _CONTRAST_MARK.get(contrast or "", "") + (f"@{plane}" if plane else "")


def _parse_role_text(item: str | Sequence[str]) -> tuple[str, str | None, str]:
    """One role as ``(sequence text, contrast, plane)``; alternatives join with ``|``.

    The contrast state and plane hold for the role as a whole, wherever they
    are written: ``"T2|STIR@sagittal"`` is a sagittal T2 or a sagittal STIR,
    ``"T1|T2+contrast"`` a contrast-enhanced T1 or T2. The core binds a role by
    one sequence text with at most one contrast mark and one plane, so
    alternatives that disagree on either are refused.
    """
    parts = split_alternatives(item)
    if not parts:
        raise ValueError(f"empty role {item!r}: name a sequence, e.g. 'FLAIR', or 'T2|STIR'")
    sequences: list[str] = []
    contrasts: set[str] = set()
    planes: set[str] = set()
    for part in parts:
        base, _, plane = part.partition("@")
        plane = plane.strip().lower()
        if plane and plane not in PLANES:
            raise ValueError(
                f"unknown plane {plane!r} in role {item!r}. Valid: {', '.join(PLANES)}"
            )
        sequence, contrast = parse_requirement(base)
        if sequence not in sequences:
            sequences.append(sequence)
        if contrast is not None:
            contrasts.add(contrast)
        if plane:
            planes.add(plane)
    if len(contrasts) > 1 or len(planes) > 1:
        raise ValueError(
            f"the alternatives of role {item!r} ask for different contrast states or planes; "
            "one role has one of each (e.g. 'T1|T2+contrast', 'T2|STIR@sagittal'). Make "
            "separate roles instead."
        )
    contrast = next(iter(contrasts)) if contrasts else None
    return "|".join(sequences), contrast, next(iter(planes)) if planes else ""


def parse_roles(roles: Sequence[str | Sequence[str]]) -> list[ReviewRole]:
    """Read the roles and make each one unambiguous.

    A bare sequence that is also requested with an explicit contrast state means
    the other state: ``["T1", "T1+contrast"]`` reads as ``T1-contrast`` and
    ``T1+contrast``, so no series can fill both and the core's role matching
    stays exact.

    Args:
        roles: E.g. ``["T1", "T1+contrast", "FLAIR"]``; ``@plane`` narrows a
            role to one plane (``"T2@sagittal"``). A role may name alternatives,
            ``"T2|STIR"``, ``"T2 or STIR"`` or ``["T2", "STIR"]``: one series
            per session, chosen among both sequences; its label is ``T2|STIR``.

    Returns:
        The roles, in the order given.

    Raises:
        ValueError: On an empty list, an unknown sequence or plane, a duplicate,
            or two roles one series could fill at once.
    """
    if not roles:
        raise ValueError("give at least one role, e.g. roles=['T1', 'T1+contrast', 'FLAIR']")
    parsed: list[tuple[str, str, str | None, str]] = []
    for item in roles:
        raw = " | ".join(split_alternatives(item)) if isinstance(item, (list, tuple)) else item
        sequence, contrast, plane = _parse_role_text(item)
        parsed.append((str(raw).strip(), sequence, contrast, plane))
    out: list[ReviewRole] = []
    for raw, sequence, contrast, plane in parsed:
        note = ""
        if contrast is None:
            siblings = {
                c for _, s, c, p in parsed if s == sequence and p == plane and c is not None
            }
            if len(siblings) > 1:
                raise ValueError(
                    f"role {raw!r} overlaps both {sequence}+contrast and {sequence}-contrast; "
                    "drop it or give its contrast state"
                )
            if siblings:
                contrast = _OPPOSITE[next(iter(siblings))]
                note = (
                    f"'{raw}' read as {_role_label(sequence, contrast, plane)} because "
                    f"{_role_label(sequence, _OPPOSITE[contrast], plane)} is also a role"
                )
        out.append(
            ReviewRole(_role_label(sequence, contrast, plane), raw, sequence, contrast, plane, note)
        )
    labels = [role.label for role in out]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"duplicate roles: {', '.join(duplicates)}")
    for position, first in enumerate(out):
        for second in out[position + 1 :]:
            same_contrast = (
                first.contrast is None
                or second.contrast is None
                or first.contrast == second.contrast
            )
            same_plane = not first.plane or not second.plane or first.plane == second.plane
            shared = set(first.sequences) & set(second.sequences)
            if shared and same_contrast and same_plane:
                raise ValueError(
                    f"roles {first.given!r} and {second.given!r} overlap: one series could "
                    "fill both. Give each a contrast state or a plane (e.g. 'T2@axial', "
                    "'T2@sagittal')."
                )
    return out


def find_role(roles: Sequence[ReviewRole], text: str) -> ReviewRole:
    """The role written as *text* (its canonical label or the text as given)."""
    wanted = text.strip().lower()
    for role in roles:
        if wanted in {role.label.lower(), role.given.lower()}:
            return role
    raise ValueError(
        f"no role {text!r} in this review. Roles: {', '.join(role.label for role in roles)}"
    )


def core_role_matches(label: str, row: Mapping[str, object]) -> bool:
    """Whether the core's role parser would bind *row* to the role *label*.

    A minimal copy of ``medmcp.batchplan.Role.matches`` (sequence, then contrast
    and plane when the role names them), used to check every confirmed
    manifest before it is written.
    """
    match = re.match(
        r"^(?P<seq>[^@+?-]+?)(?:(?P<mark>[+?-])contrast)?(?:@(?P<plane>\w+))?$", label.strip()
    )
    if match is None:
        return False
    contrast = {"+": "yes", "-": "no", "?": "unknown"}.get(match.group("mark") or "", "")
    plane = (match.group("plane") or "").lower()
    if str(row.get("sequence", "")).strip().lower() != match.group("seq").strip().lower():
        return False
    if contrast and str(row.get("contrast", "")).strip().lower() != contrast:
        return False
    return not plane or str(row.get("plane", "")).strip().lower() == plane


# --------------------------------------------------------------------------- #
# Series facts
# --------------------------------------------------------------------------- #


def _number(value: object) -> float | None:
    try:
        number = float(cast("float", value))
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _flag(value: object) -> bool | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip()
    return {"True": True, "False": False}.get(text)


def _dimension(row: Mapping[str, object]) -> tuple[str, str]:
    """``("3D" | "2D" | "unknown", source)`` from MRAcquisitionType, else spacing."""
    flag = _flag(row.get("is_3d"))
    if flag is not None:
        return ("3D" if flag else "2D"), "MRAcquisitionType"
    sizes = [_number(row.get(key)) for key in ("voxel_x_mm", "voxel_y_mm", "voxel_z_mm")]
    known = [size for size in sizes if size is not None and size > 0]
    if len(known) == 3:
        isotropic = max(known) / min(known) <= _ISOTROPIC_RATIO and max(known) <= _ISOTROPIC_MAX_MM
        return ("3D" if isotropic else "2D"), "voxel spacing"
    return "unknown", ""


def _thickness(row: Mapping[str, object]) -> float | None:
    value = _number(row.get("slice_thickness_mm"))
    return value if value is not None else _number(row.get("voxel_z_mm"))


def _series_number_value(row: Mapping[str, object]) -> float | None:
    return _number(row.get("series_number"))


def _inplane_area(row: Mapping[str, object]) -> float | None:
    x, y = _number(row.get("voxel_x_mm")), _number(row.get("voxel_y_mm"))
    return None if x is None or y is None else x * y


def _centre(row: Mapping[str, object]) -> tuple[float, float, float] | None:
    parts = [_number(part) for part in str(row.get("center_mm", "")).split(";")]
    if len(parts) != 3 or any(part is None for part in parts):
        return None
    x, y, z = cast("list[float]", parts)
    return (x, y, z)


def _fmt(value: float | None, unit: str = "") -> str:
    return "?" if value is None else f"{value:g}{unit}"


def _series_number(row: Mapping[str, object]) -> str:
    value = _number(row.get("series_number"))
    return "" if value is None else f"{value:g}"


def series_facts(row: Mapping[str, object], manifest_row: int) -> dict[str, Any]:
    """What a reader needs to tell one candidate series from another."""
    dimension, source = _dimension(row)
    x, y = _number(row.get("voxel_x_mm")), _number(row.get("voxel_y_mm"))
    return {
        "manifest_row": manifest_row,
        "path": str(row.get("path", "")),
        "series_uid": str(row.get("series_uid", "")),
        "series_number": _series_number(row),
        "description": str(row.get("series_description", "")),
        "sequence": str(row.get("sequence", "")),
        "contrast": str(row.get("contrast", "")),
        "plane": str(row.get("plane", "")),
        "slice_thickness_mm": _thickness(row),
        "dimension": dimension,
        "dimension_source": source,
        "inplane_mm": "" if x is None or y is None else f"{x:g} x {y:g}",
        "matrix": str(row.get("matrix", "")),
        "derived": bool(_flag(row.get("is_derived"))),
        "localizer": bool(_flag(row.get("is_localizer"))),
        "object_kind": str(row.get("object_kind", "")),
        "acquisition_time": str(row.get("acquisition_time", "")),
        "center_mm": str(row.get("center_mm", "")),
        "n_slices": _series_number({"series_number": row.get("n_slices")}),
        "coverage_mm": _through_extent(row),
        "label_conflict": label_conflict(row),
    }


def series_name(facts: Mapping[str, Any]) -> str:
    """``#7 'T1 MPRAGE'``: the series number and description, or the file name."""
    number = f"#{facts['series_number']} " if facts.get("series_number") else ""
    described = str(facts.get("description", "")).strip()
    return number + (f"'{described}'" if described else Path(str(facts.get("path", ""))).name)


def describe_series(facts: Mapping[str, Any]) -> str:
    """One line with every criterion the rules look at."""
    dimension = facts["dimension"] + (
        f" ({facts['dimension_source']})" if facts.get("dimension_source") else ""
    )
    parts = [
        series_name(facts),
        facts.get("plane") or "plane ?",
        f"{_fmt(facts.get('slice_thickness_mm'), ' mm')} slices",
        dimension,
        f"in-plane {facts['inplane_mm']} mm" if facts.get("inplane_mm") else "in-plane ?",
        f"{facts['n_slices']} slices" if facts.get("n_slices") else "slices ?",
        f"covers {facts['coverage_mm']:.0f} mm" if facts.get("coverage_mm") else "coverage ?",
        "derived/reformatted" if facts.get("derived") else "original",
        f"contrast {facts.get('contrast') or '?'}",
        f"acquired {facts['acquisition_time']}" if facts.get("acquisition_time") else "time ?",
    ]
    if facts.get("localizer"):
        parts.insert(1, "localizer")
    return ", ".join(str(part) for part in parts)


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #


@dataclass
class _Candidate:
    facts: dict[str, Any]
    row: Mapping[str, object]


def _names(candidates: Sequence[_Candidate]) -> str:
    shown = ", ".join(series_name(c.facts) for c in candidates[:_MAX_LABELLED])
    more = f" and {len(candidates) - _MAX_LABELLED} more" if len(candidates) > _MAX_LABELLED else ""
    return shown + more


def _narrow(
    rule: str,
    candidates: list[_Candidate],
    kept: list[_Candidate],
    why_kept: str,
    why_dropped: str,
) -> tuple[list[_Candidate], str]:
    if not kept or len(kept) == len(candidates):
        return candidates, ""
    dropped = [c for c in candidates if c not in kept]
    return kept, f"{rule}: kept {_names(kept)} ({why_kept}) over {_names(dropped)} ({why_dropped})"


def _best_by(
    rule: str,
    candidates: list[_Candidate],
    value: Callable[[Mapping[str, object]], float | None],
    *,
    digits: int,
    smaller: bool,
    unit: str,
    what: str,
) -> tuple[list[_Candidate], str]:
    values = {id(c): value(c.row) for c in candidates}
    known = [v for v in values.values() if v is not None]
    if not known:
        return candidates, ""
    best = round(min(known) if smaller else max(known), digits)
    rounded = {key: None if v is None else round(v, digits) for key, v in values.items()}
    kept = [c for c in candidates if rounded[id(c)] == best]
    dropped_values = sorted({_fmt(rounded[id(c)], unit) for c in candidates if c not in kept})
    return _narrow(
        rule, candidates, kept, f"{what} {best:g}{unit}", f"{what} {', '.join(dropped_values)}"
    )


def _through_extent(row: Mapping[str, object]) -> float | None:
    """Through-plane coverage in mm.

    The index's ``extent_mm`` (span of the slice positions) when there is one,
    else slices times spacing (else thickness).
    """
    extent = _number(row.get("extent_mm"))
    if extent is not None and extent > 0:
        return extent
    slices = _number(row.get("n_slices"))
    spacing = _number(row.get("voxel_z_mm")) or _thickness(row)
    if slices is None or slices <= 0 or spacing is None or spacing <= 0:
        return None
    return slices * spacing


def _z_range(row: Mapping[str, object]) -> tuple[float, float] | None:
    """The patient z-interval a DICOM series covers, from its centre and size.

    Axial: slices x spacing around the centre. Sagittal / coronal: the image
    rows (which run along z) x the row spacing. NIfTI and oblique series give
    None (their matrix does not say which axis is z).
    """
    centre = _centre(row)
    if centre is None or str(row.get("input_kind", "")) != "dicom":
        return None
    plane = str(row.get("plane", ""))
    if plane == "axial":
        extent = _through_extent(row)
    elif plane in {"sagittal", "coronal"}:
        rows_px = _number(str(row.get("matrix", "")).partition("x")[0])
        spacing = _number(row.get("voxel_y_mm"))
        extent = None if rows_px is None or spacing is None else rows_px * spacing
    else:
        extent = None
    if extent is None or extent <= 0:
        return None
    return centre[2] - extent / 2, centre[2] + extent / 2


def label_conflict(row: Mapping[str, object]) -> str:
    """Why the file name and the header disagree about what the series is, or empty.

    Catches what the index marked (a BIDS suffix or name contradicted by the
    description or TR/TE) and an angiography label that names the other vessel
    tree than the header (``acq-MRV`` whose description says ``3DTOF``).
    """
    evidence = str(row.get("sequence_evidence", ""))
    if str(row.get("sequence_confidence", "")) == "low" and ", but " in evidence:
        return f"the index labels disagree: {evidence}"
    name = normalise_text(Path(str(row.get("path", ""))).name)
    # The description names the series; a protocol name is often the exam's
    # ("MRA MRV OPTIONS") and says nothing about this series.
    described = normalise_text(str(row.get("series_description", "")))
    for named, other, kind in ((_VENOUS, _ARTERIAL, "venous"), (_ARTERIAL, _VENOUS, "arterial")):
        in_name, in_header = named.search(name), other.search(described)
        if in_name is not None and in_header is not None and not named.search(described):
            return (
                f"the file name says {kind} angiography ('{in_name.group(0)}') but the header "
                f"says '{in_header.group(0)}' ({row.get('series_description', '')})"
            )
    return ""


def _copy_key(row: Mapping[str, object]) -> tuple[str, ...] | None:
    """What identical copies of one acquisition share; None when it cannot be told."""
    number, time = _series_number(row), str(row.get("acquisition_time", ""))
    if not number or not time:
        return None
    return (
        number,
        time,
        str(row.get("plane", "")),
        _fmt(_thickness(row)),
        _fmt(_number(row.get("voxel_x_mm"))),
        _fmt(_number(row.get("voxel_y_mm"))),
        _fmt(_number(row.get("n_slices"))),
        str(row.get("matrix", "")),
    )


def _same_place(a: Mapping[str, object], b: Mapping[str, object]) -> bool:
    first, second = _centre(a), _centre(b)
    if first is None or second is None:
        return True
    return float(np.linalg.norm(np.subtract(first, second))) <= _COPY_CENTRE_MM


def _stations(candidates: list[_Candidate]) -> list[list[_Candidate]]:
    """Candidates grouped by station: z-extents overlapping enough are one station.

    Uses the z-intervals when every candidate has one, else the centre distance.
    """
    ranges = [_z_range(c.row) for c in candidates]
    centres = [_centre(c.row) for c in candidates]
    if all(r is not None for r in ranges):
        intervals = cast("list[tuple[float, float]]", ranges)

        def together(i: int, j: int) -> bool:
            (a0, a1), (b0, b1) = intervals[i], intervals[j]
            overlap = min(a1, b1) - max(a0, b0)
            smaller = min(a1 - a0, b1 - b0)
            return smaller > 0 and overlap / smaller >= STATION_OVERLAP

    elif all(c is not None for c in centres):
        points = cast("list[tuple[float, float, float]]", centres)

        def together(i: int, j: int) -> bool:
            return float(np.linalg.norm(np.subtract(points[i], points[j]))) <= REGION_DISTANCE_MM

    else:
        return [candidates]
    parent = list(range(len(candidates)))

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            if together(i, j):
                parent[root(j)] = root(i)
    groups: dict[int, list[_Candidate]] = {}
    for i, candidate in enumerate(candidates):
        groups.setdefault(root(i), []).append(candidate)
    return list(groups.values())


def _complement_stem(description: str) -> tuple[str, frozenset[str]]:
    text = normalise_text(description)
    tokens = frozenset(m.group(0).replace(" ", "") for m in _COMPLEMENT_TOKENS.finditer(text))
    stem = _COMPLEMENT_TOKENS.sub(" ", text).split()
    return " ".join(stem), tokens


@dataclass
class _RuleContext:
    planes: list[str]


@dataclass
class _RuleOutcome:
    kept: list[_Candidate]
    sentence: str = ""
    stop: Status | None = None
    only_derived: bool = False


def _apply_rule(rule: str, candidates: list[_Candidate], context: _RuleContext) -> _RuleOutcome:
    """Apply one rule to the candidates; an empty sentence means it had no effect."""
    if rule == "drop_localizers_derived":
        localizers = [
            c
            for c in candidates
            if c.facts["localizer"]
            or c.facts["object_kind"] not in {"", "image"}
            or c.facts["sequence"] in {"localizer", "calibration"}
        ]
        rest = [c for c in candidates if c not in localizers]
        if not rest:
            return _RuleOutcome(
                [], f"{rule}: every candidate is a localizer or mask: {_names(localizers)}"
            )
        original = [c for c in rest if not c.facts["derived"]]
        if not original:
            sentence = (
                f"{rule}: only derived or reformatted series ({_names(rest)}); kept them, "
                "flagged only_derived"
            )
            if localizers:
                sentence += f"; dropped localizers {_names(localizers)}"
            return _RuleOutcome(rest, sentence, only_derived=True)
        kept, sentence = _narrow(
            rule, candidates, original, "original acquisition", "localizer, mask or derived"
        )
        return _RuleOutcome(kept, sentence)
    if rule == "requested_plane":
        for plane in context.planes:
            kept = [c for c in candidates if c.facts["plane"] == plane]
            if kept:
                return _RuleOutcome(
                    *_narrow(rule, candidates, kept, f"{plane}, as the criteria ask", "other plane")
                )
        return _RuleOutcome(candidates)
    if rule == "identical_copies":
        kept: list[_Candidate] = []
        notes: list[str] = []
        for candidate in candidates:
            key = _copy_key(candidate.row)
            twin = next(
                (
                    k
                    for k in kept
                    if key is not None
                    and _copy_key(k.row) == key
                    and _same_place(k.row, candidate.row)
                ),
                None,
            )
            if twin is None:
                kept.append(candidate)
                continue
            twin.facts.setdefault("copies", []).append(candidate.facts["manifest_row"])
            candidate.facts["copy_of"] = twin.facts["manifest_row"]
            notes.append(f"{series_name(candidate.facts)} is a copy of {series_name(twin.facts)}")
        if not notes:
            return _RuleOutcome(candidates)
        return _RuleOutcome(
            kept,
            f"{rule}: identical copies of one acquisition (same series number, acquisition "
            f"time and geometry, other series UID): {'; '.join(notes)}; each counts once",
        )
    if rule == "complementary_series":
        groups: dict[str, list[_Candidate]] = {}
        for candidate in candidates:
            stem, tokens = _complement_stem(candidate.facts["description"])
            if stem and tokens:
                groups.setdefault(stem, []).append(candidate)
        for members in groups.values():
            token_sets = {_complement_stem(m.facts["description"])[1] for m in members}
            if len(members) > 1 and len(token_sets) > 1:
                return _RuleOutcome(
                    candidates,
                    f"{rule}: complementary_pair? {_names(members)} differ only in "
                    "phase-encoding direction or b-value, so they may belong together "
                    "(distortion correction, b0 + b-value) rather than be alternatives",
                    stop="needs_decision",
                )
        return _RuleOutcome(candidates)
    if rule == "same_station":
        stations = _stations(candidates)
        if len(stations) < 2:
            return _RuleOutcome(candidates)
        listed = "; ".join(_names(group) for group in stations)
        return _RuleOutcome(
            candidates,
            f"{rule}: the candidates cover {len(stations)} different stations along the body "
            f"(z-extents overlap less than {STATION_OVERLAP:.0%}): {listed}. They are not "
            "alternatives: pick the station the pipeline needs, or run a one-input pipeline "
            "over every station from the select_series manifest",
            stop="multiple_stations",
        )
    if rule == "full_coverage":
        extents = {id(c): _through_extent(c.row) for c in candidates}
        known = [v for v in extents.values() if v is not None]
        if len(known) < len(candidates) or not known:
            return _RuleOutcome(candidates)
        largest = max(known)
        kept = [c for c in candidates if cast("float", extents[id(c)]) >= COVERAGE_SHARE * largest]
        partial = ", ".join(
            f"{series_name(c.facts)} {cast('float', extents[id(c)]):.0f} mm"
            for c in candidates
            if c not in kept
        )
        kept_out, sentence = _narrow(
            rule,
            candidates,
            kept,
            f"covers at least {COVERAGE_SHARE:.0%} of the largest extent, {largest:.0f} mm",
            f"partial coverage: {partial}",
        )
        return _RuleOutcome(kept_out, sentence)
    if rule == "prefer_3d":
        kept = [c for c in candidates if c.facts["dimension"] == "3D"]
        return _RuleOutcome(*_narrow(rule, candidates, kept, "3D", "2D or unknown"))
    if rule == "thinnest_slices":
        return _RuleOutcome(
            *_best_by(
                rule,
                candidates,
                _thickness,
                digits=_THICKNESS_DIGITS,
                smaller=True,
                unit=" mm",
                what="slice thickness",
            )
        )
    if rule == "highest_inplane_resolution":
        return _RuleOutcome(
            *_best_by(
                rule,
                candidates,
                _inplane_area,
                digits=_AREA_DIGITS,
                smaller=True,
                unit=" mm²",
                what="in-plane voxel area",
            )
        )
    if rule == "latest_series":
        numbers = [_number(c.row.get("series_number")) for c in candidates]
        if all(n is not None for n in numbers) and len(set(numbers)) > 1:
            return _RuleOutcome(
                *_best_by(
                    rule,
                    candidates,
                    _series_number_value,
                    digits=0,
                    smaller=False,
                    unit="",
                    what="series number",
                )
            )
        times = [str(c.row.get("acquisition_time", "")) for c in candidates]
        if all(times) and len(set(times)) > 1:
            latest = max(times)
            kept = [c for c in candidates if str(c.row.get("acquisition_time", "")) == latest]
            return _RuleOutcome(
                *_narrow(
                    rule, candidates, kept, f"acquired {latest}", "acquired earlier in the session"
                )
            )
        return _RuleOutcome(candidates)
    raise ValueError(f"unknown rule {rule!r}")  # validated before; kept for safety


def validate_rule_order(prefer: Sequence[str] | None) -> list[str]:
    """The rule order to apply: the default, or the given names (validated).

    Raises:
        ValueError: On an unknown or repeated rule name; valid names are listed.
    """
    if prefer is None or len(prefer) == 0:
        return list(DEFAULT_RULE_ORDER)
    order = [str(name).strip() for name in prefer]
    unknown = [name for name in order if name not in RULES]
    if unknown:
        raise ValueError(f"unknown rule(s) {unknown}. Valid rules, in the default order: {RULES}")
    repeated = sorted({name for name in order if order.count(name) > 1})
    if repeated:
        raise ValueError(f"rule(s) listed twice: {repeated}")
    return order


# --------------------------------------------------------------------------- #
# Review
# --------------------------------------------------------------------------- #

Unit = tuple[str, str, str]


@dataclass
class ReviewRow:
    """One subject x session x role.

    Attributes:
        unit: ``(collection, subject_id, session_id)``.
        session_index: Session number of the subject, or None.
        role: The role's canonical label.
        status: One of :data:`STATUSES`.
        chosen: The picked series (``ok`` only).
        reason: The rule steps that decided, in words.
        steps: ``{"rule", "effect"}`` for each rule that had an effect.
        candidates: Every series that could fill the role, chosen one included.
        tied: Manifest rows of the series the person chooses between
            (``needs_decision``, ``multiple_stations``).
        only_derived: Every usable candidate was derived or reformatted.
    """

    unit: Unit
    session_index: int | None
    role: str
    status: Status
    chosen: dict[str, Any] | None
    reason: str
    steps: list[dict[str, str]] = field(default_factory=lambda: [])
    candidates: list[dict[str, Any]] = field(default_factory=lambda: [])
    tied: list[int] = field(default_factory=lambda: [])
    only_derived: bool = False

    def alternatives(self) -> list[dict[str, Any]]:
        """The candidates other than the chosen series."""
        chosen = None if self.chosen is None else self.chosen["manifest_row"]
        return [c for c in self.candidates if c["manifest_row"] != chosen]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form, as stored in the review record."""
        return {
            "collection": self.unit[0],
            "subject_id": self.unit[1],
            "session_id": self.unit[2],
            "session_index": self.session_index,
            "role": self.role,
            "status": self.status,
            "chosen": self.chosen,
            "reason": self.reason,
            "steps": self.steps,
            "candidates": self.candidates,
            "tied": self.tied,
            "only_derived": self.only_derived,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReviewRow:
        """Read a row back from the review record."""
        return cls(
            unit=(str(data["collection"]), str(data["subject_id"]), str(data["session_id"])),
            session_index=cast("int | None", data.get("session_index")),
            role=str(data["role"]),
            status=cast("Status", data["status"]),
            chosen=cast("dict[str, Any] | None", data.get("chosen")),
            reason=str(data.get("reason", "")),
            steps=list(cast("list[dict[str, str]]", data.get("steps", []))),
            candidates=list(cast("list[dict[str, Any]]", data.get("candidates", []))),
            tied=[int(v) for v in cast("list[int]", data.get("tied", []))],
            only_derived=bool(data.get("only_derived", False)),
        )


@dataclass
class Review:
    """The review table and how it was made."""

    roles: list[ReviewRole]
    rule_order: list[str]
    rows: list[ReviewRow]
    criteria_planes: list[str]

    def counts(self) -> dict[str, int]:
        """Rows per status."""
        return {status: sum(row.status == status for row in self.rows) for status in STATUSES}

    def counts_by_role(self) -> dict[str, dict[str, int]]:
        """Rows per status, per role."""
        return {
            role.label: {
                status: sum(row.role == role.label and row.status == status for row in self.rows)
                for status in STATUSES
            }
            for role in self.roles
        }


def _candidate_mask(frame: pd.DataFrame, role: ReviewRole) -> pd.Series:
    mask = frame["sequence"].astype(str).isin(role.sequences)
    if role.plane:
        mask &= frame["plane"].astype(str) == role.plane
    if role.contrast is not None:
        mask &= frame["contrast"].astype(str).isin([role.contrast, "unknown"])
    return cast("pd.Series", mask)


def _unit_of(row: Mapping[str, object]) -> Unit:
    return (
        str(row.get("collection", "")),
        str(row.get("subject_id", "")),
        str(row.get("session_id", "")),
    )


def _tie_reason(tied: list[_Candidate]) -> str:
    keys = {
        "description": "description",
        "plane": "plane",
        "dimension": "2D/3D",
        "slice_thickness_mm": "slice thickness",
        "inplane_mm": "in-plane voxel size",
        "derived": "derived/original",
        "series_number": "series number",
        "acquisition_time": "acquisition time",
        "contrast": "contrast",
    }
    differing = [name for key, name in keys.items() if len({str(c.facts[key]) for c in tied}) > 1]
    names = _names(tied)
    if not differing:
        return (
            f"tie: {names} are identical on every criterion ({', '.join(keys.values())}); "
            "possibly the same series stored twice"
        )
    if differing == ["contrast"]:
        states = " vs ".join(sorted({str(c.facts["contrast"]) for c in tied}))
        return f"tie: {names} differ only in contrast certainty ({states})"
    return (
        f"tie: {names} still differ in {', '.join(differing)}, which no rule in the order decides"
    )


def build_review(
    frame: pd.DataFrame,
    roles: Sequence[str | Sequence[str]],
    *,
    prefer: Sequence[str] | None = None,
    criteria: Mapping[str, Any] | None = None,
    scope: Mapping[Unit, int | None] | None = None,
) -> Review:
    """Pick one series per subject x session x role, or say why not.

    Args:
        frame: The ``select_series`` manifest, read with
            :func:`~medmcp_cohort.engine.dataset_query.load_index`.
        roles: The roll-out's inputs, e.g. ``["T1", "T1+contrast", "FLAIR"]``.
        prefer: Rule names in the order to apply them (default
            :data:`DEFAULT_RULE_ORDER`); rules left out are not applied.
        criteria: The selection criteria as applied (for ``requested_plane``).
        scope: Every subject-session the selection looked at, with its session
            index; those without a selected series get ``missing`` rows. None
            reviews the subject-sessions of the manifest only.

    Returns:
        The :class:`Review`, one row per subject-session and role.
    """
    parsed = parse_roles(roles)
    order = validate_rule_order(prefer)
    planes = [str(p) for p in cast("list[object]", (criteria or {}).get("plane") or [])]
    context = _RuleContext(planes)
    frame = frame.reset_index(drop=True)
    records = cast("list[dict[str, object]]", frame.to_dict("records"))
    units: dict[Unit, list[int]] = {}
    for position, record in enumerate(records):
        units.setdefault(_unit_of(record), []).append(position)
    for unit in scope or {}:
        units.setdefault(unit, [])
    masks = {role.label: _candidate_mask(frame, role) for role in parsed}
    # Roles that name their contrast are decided first, so a series already taken
    # by "T1+contrast" is no longer offered to the complementary "T1-contrast".
    evaluation = sorted(parsed, key=lambda role: bool(role.note))

    def session_index(unit: Unit) -> int | None:
        positions = units[unit]
        if not positions:
            return (scope or {}).get(unit)
        number = _number(records[positions[0]].get("session_index"))
        return None if number is None else int(number)

    out: dict[tuple[Unit, str], ReviewRow] = {}
    for unit, positions in units.items():
        taken: dict[int, str] = {}
        decided: dict[str, ReviewRow] = {}
        for role in evaluation:
            pool = [p for p in positions if bool(masks[role.label].iloc[p])]
            candidates = [_Candidate(series_facts(records[p], p), records[p]) for p in pool]
            facts = [c.facts for c in candidates]
            for item in facts:
                if item["manifest_row"] in taken:
                    item["chosen_for"] = taken[item["manifest_row"]]
            if not candidates:
                present = sorted(
                    {
                        str(records[p].get("sequence", ""))
                        + _CONTRAST_MARK.get(str(records[p].get("contrast", "")), "")
                        for p in positions
                    }
                )
                row = ReviewRow(
                    unit,
                    session_index(unit),
                    role.label,
                    "missing",
                    None,
                    f"no {role.label} series in this session (selected here: "
                    f"{', '.join(present) or 'nothing'})",
                )
                out[(unit, role.label)] = decided[role.label] = row
                continue
            remaining = [c for c in candidates if c.facts["manifest_row"] not in taken]
            steps: list[dict[str, str]] = []
            if len(remaining) < len(candidates):
                gone = [c for c in candidates if c not in remaining]
                steps.append(
                    {
                        "rule": "one_role_per_series",
                        "effect": f"one_role_per_series: {_names(gone)} already chosen for "
                        f"{', '.join(sorted({taken[c.facts['manifest_row']] for c in gone}))}",
                    }
                )
            stopped: Status | None = None
            only_derived = False
            for rule in order:
                # The exclusion rule runs even on a single candidate: a lone
                # localizer is no candidate, a lone reformat is flagged.
                if not remaining or (len(remaining) == 1 and rule != "drop_localizers_derived"):
                    continue
                outcome = _apply_rule(rule, remaining, context)
                remaining = outcome.kept
                only_derived = only_derived or outcome.only_derived
                if outcome.sentence:
                    steps.append({"rule": rule, "effect": outcome.sentence})
                if outcome.stop is not None:
                    stopped = outcome.stop
                    break
            status: Status
            chosen: dict[str, Any] | None = None
            tied: list[int] = []
            if not remaining and not any(c.facts["manifest_row"] in taken for c in candidates):
                status = "missing"
                reason_end = f"no usable {role.label} series"
            elif not remaining:
                status = "needs_decision"
                reason_end = "every candidate is already chosen for another role"
            elif stopped is not None:
                status = stopped
                tied = [c.facts["manifest_row"] for c in remaining]
                reason_end = (
                    "choose one station (or exclude)"
                    if stopped == "multiple_stations"
                    else "choose one series (or exclude)"
                )
            elif len(remaining) > 1:
                status = "needs_decision"
                tied = [c.facts["manifest_row"] for c in remaining]
                reason_end = _tie_reason(remaining)
            else:
                pick = remaining[0]
                copies = len(pick.facts.get("copies", []))
                reason_end = (
                    f"only candidate: {series_name(pick.facts)}"
                    if len(candidates) - copies == 1
                    else f"chosen: {series_name(pick.facts)}"
                )
                status, chosen = ("only_derived" if only_derived else "ok"), pick.facts
                extents = [c.facts["coverage_mm"] for c in candidates if c.facts["coverage_mm"]]
                own = pick.facts["coverage_mm"]
                if own and extents and own < PARTIAL_WARNING_SHARE * max(extents):
                    reason_end += (
                        f"; partial coverage? it covers {own:.0f} mm, "
                        f"{own / max(extents):.0%} of the largest candidate's {max(extents):.0f} mm"
                    )
                if pick.facts["label_conflict"]:
                    status, chosen = "needs_decision", None
                    tied = [pick.facts["manifest_row"]]
                    reason_end += f"; but {pick.facts['label_conflict']}"
                elif role.contrast is not None and pick.facts["contrast"] == "unknown":
                    partner = _role_label(role.sequence, _OPPOSITE[role.contrast], role.plane)
                    partner_row = decided.get(partner)
                    partner_ok = (
                        role.note
                        and partner_row is not None
                        and partner_row.chosen is not None
                        and partner_row.chosen["contrast"] == _OPPOSITE[role.contrast]
                    )
                    if partner_ok and partner_row is not None and partner_row.chosen is not None:
                        reason_end += (
                            f"; its contrast is unknown, read as {role.label} because the "
                            f"session's {partner} is {series_name(partner_row.chosen)} "
                            f"(contrast {partner_row.chosen['contrast']})"
                        )
                    else:
                        status, chosen = "needs_decision", None
                        tied = [pick.facts["manifest_row"]]
                        reason_end += (
                            f"; but its contrast is unknown, so it cannot be confirmed as "
                            f"{role.label}"
                        )
            if chosen is not None:
                taken[chosen["manifest_row"]] = role.label
            reason = "; ".join([*(s["effect"] for s in steps), reason_end])
            if len(candidates) > 1 and chosen is not None:
                reason = f"{len(candidates)} candidates; {reason}"
            row = ReviewRow(
                unit,
                session_index(unit),
                role.label,
                status,
                chosen,
                reason,
                steps,
                facts,
                tied,
                only_derived,
            )
            out[(unit, role.label)] = decided[role.label] = row

    def order_key(unit: Unit) -> tuple[Any, ...]:
        index = session_index(unit)
        return (natural_key(unit[0]), natural_key(unit[1]), index or 0, natural_key(unit[2]))

    rows = [out[(unit, role.label)] for unit in sorted(units, key=order_key) for role in parsed]
    return Review(parsed, order, rows, planes)


#: Display order: rows needing action first, then the flagged, then the rest.
STATUS_ORDER: Final[dict[str, int]] = {
    "needs_decision": 0,
    "multiple_stations": 1,
    "only_derived": 2,
    "missing": 3,
    "ok": 4,
}


def action_order(rows: Sequence[ReviewRow]) -> list[ReviewRow]:
    """The rows with those needing action first; subject and session order kept within."""
    return sorted(rows, key=lambda row: STATUS_ORDER[row.status])


def short_path(path: str, keep: int = 2) -> str:
    """The last *keep* parts of a path, the rest elided: ``…/series_dir/file.dcm``."""
    parts = [part for part in str(path).split("/") if part]
    if len(parts) <= keep:
        return str(path)
    tail = "/".join(parts[-keep:])
    return f"…/{tail}" if len(tail) <= 60 else f"…/{tail[:24]}…{tail[-32:]}"


def review_frame(review: Review) -> pd.DataFrame:
    """The review as a table: one row per subject x session x role, action first."""
    records: list[dict[str, object]] = []
    for row in action_order(review.rows):
        chosen = row.chosen or {}
        records.append(
            {
                "collection": row.unit[0],
                "subject_id": row.unit[1],
                "session_id": row.unit[2],
                "session_index": "" if row.session_index is None else row.session_index,
                "role": row.role,
                "status": row.status,
                "only_derived": row.only_derived,
                "chosen_series_number": chosen.get("series_number", ""),
                "chosen_description": chosen.get("description", ""),
                "chosen_path": chosen.get("path", ""),
                "chosen_series_uid": chosen.get("series_uid", ""),
                "n_candidates": len(row.candidates),
                "reason": row.reason,
                "alternatives": " | ".join(describe_series(a) for a in row.alternatives()),
            }
        )
    return pd.DataFrame(records, columns=pd.Index(REVIEW_COLUMNS))


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hashed(path: Path | None) -> dict[str, str | None]:
    if path is None or not path.is_file():
        return {"path": None if path is None else str(path), "sha256": None}
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def selection_stem(manifest: Path) -> str:
    """``selection`` for ``selection_series.csv``; the file stem otherwise."""
    return (
        manifest.name.removesuffix("_series.csv")
        if manifest.name.endswith("_series.csv")
        else manifest.stem
    )


def review_stem(path: Path) -> tuple[Path, str]:
    """The folder and ``<name>`` of a review, given any of its files."""
    for suffix in ("_review.csv", "_review.html", "_review.json"):
        if path.name.endswith(suffix):
            return path.parent, path.name.removesuffix(suffix)
    raise ValueError(
        f"{path} is not a review_selection output: pass the <name>_review.csv it returned"
    )


#: Criteria that decide which subject-sessions a selection is about (not which
#: series): a session they keep but without a matching series is a missing row.
_SCOPE_CRITERIA: Final = ("collection", "subjects", "session_index", "modality")

#: How sessions are formed, said with every review.
SESSION_NOTE: Final = (
    "Sessions are as the index groups them: DICOM by PatientID + study date "
    "(StudyInstanceUID only when there is no date), so series of one visit spread over "
    "several studies are one session; BIDS by the ses- folder."
)


def _selection_scope(
    index_path: Path | None, criteria: Mapping[str, Any]
) -> dict[Unit, int | None] | None:
    """Subject-sessions of the index within the selection's unit-level criteria."""
    if index_path is None or not index_path.is_file():
        return None
    from medmcp_cohort.engine.dataset_query import select_from_index

    scoped: dict[str, Any] = {key: criteria[key] for key in _SCOPE_CRITERIA if key in criteria}
    # A session holding only a scout is still a session of the cohort.
    scoped.update(include_localizers=True, include_masks=True)
    frame = select_from_index(load_index(index_path), scoped).selected
    scope: dict[Unit, int | None] = {}
    for record in cast("list[dict[str, object]]", frame.to_dict("records")):
        number = _number(record.get("session_index"))
        scope.setdefault(_unit_of(record), None if number is None else int(number))
    return scope


@dataclass
class ReviewFiles:
    """Where a review was written."""

    csv: Path
    html: Path
    record: Path
    frame: pd.DataFrame


def run_review(
    manifest_path: Path,
    roles: Sequence[str | Sequence[str]],
    *,
    prefer: Sequence[str] | None = None,
    output_dir: Path | None = None,
) -> tuple[Review, ReviewFiles, dict[str, Any]]:
    """Review a ``select_series`` manifest and write the CSV, HTML and record.

    Args:
        manifest_path: The ``<name>_series.csv`` of ``select_series``.
        roles: The roll-out's inputs.
        prefer: Rule order (default :data:`DEFAULT_RULE_ORDER`).
        output_dir: Folder for the files (default: next to the manifest).

    Returns:
        ``(review, files, record)``.

    Raises:
        FileNotFoundError: If the manifest is missing.
        ValueError: On a bad role or rule, or a file that is not a manifest.
    """
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} not found; pass the selection_path of select_series")
    frame = load_index(manifest)
    stem = selection_stem(manifest)
    criteria_path = manifest.with_name(f"{stem}_criteria.json")
    criteria: dict[str, Any] = {}
    index_path: Path | None = None
    index_at_selection: str | None = None
    if criteria_path.is_file():
        saved = cast("dict[str, Any]", json.loads(criteria_path.read_text(encoding="utf-8")))
        criteria = cast("dict[str, Any]", saved.get("criteria") or {})
        if saved.get("index_path"):
            index_path = Path(str(saved["index_path"]))
        index_at_selection = cast("str | None", saved.get("index_sha256"))
    scope = _selection_scope(index_path, criteria)
    review = build_review(frame, roles, prefer=prefer, criteria=criteria, scope=scope)
    index_info = _hashed(index_path)
    if index_at_selection and index_info["sha256"] and index_info["sha256"] != index_at_selection:
        raise ValueError(
            f"the index {index_path} changed since select_series wrote {manifest.name}; "
            "re-run select_series, then review the new manifest"
        )
    out_dir = Path(output_dir) if output_dir is not None else manifest.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    table = review_frame(review)
    csv_path = out_dir / f"{stem}_review.csv"
    table.to_csv(csv_path, index=False)
    record: dict[str, Any] = {
        "kind": "medmcp-cohort review_selection",
        "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "rule_version": RULE_VERSION,
        "rule_order": review.rule_order,
        "rules": {name: RULES[name] for name in review.rule_order},
        "roles": [{"label": r.label, "given": r.given, "note": r.note} for r in review.roles],
        "manifest": _hashed(manifest),
        "criteria": _hashed(criteria_path if criteria_path.is_file() else None),
        "index": _hashed(index_path),
        "index_sha256_at_selection": index_at_selection,
        "criteria_planes": review.criteria_planes,
        "session_note": SESSION_NOTE,
        "scope": (
            "subject-sessions of the index within the selection's "
            + ", ".join(_SCOPE_CRITERIA)
            + " criteria"
            if scope is not None
            else "subject-sessions of the manifest (no index found)"
        ),
        "review_csv": _hashed(csv_path),
        "counts": review.counts(),
        "counts_by_role": review.counts_by_role(),
        "rows": [row.to_dict() for row in review.rows],
    }
    record_path = out_dir / f"{stem}_review.json"
    record_path.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    html_path = out_dir / f"{stem}_review.html"
    html_path.write_text(render_html(review, record), encoding="utf-8")
    return review, ReviewFiles(csv_path, html_path, record_path, table), record


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #

_STYLE = """
:root { --bg:#fbfbfa; --fg:#1d1d1b; --muted:#5f5e5a; --line:#dcdad3; --card:#ffffff;
  --ok-bg:#e3f1e6; --ok-fg:#1d5b2e; --nd-bg:#fbe7c7; --nd-fg:#7a4a00;
  --mi-bg:#f6dcdc; --mi-fg:#8a1c1c; --od-bg:#e2e7f6; --od-fg:#28407a; }
@media (prefers-color-scheme: dark) { :root { --bg:#191918; --fg:#ecebe6; --muted:#a8a69e;
  --line:#3a3936; --card:#222220; --ok-bg:#1f3a27; --ok-fg:#a6dcb3; --nd-bg:#47361a;
  --nd-fg:#f3cf8f; --mi-bg:#4a2323; --mi-fg:#f1aaaa; --od-bg:#24304d;
  --od-fg:#b6c6f2; } }
* { box-sizing:border-box; }
body { margin:0; padding:16px; background:var(--bg); color:var(--fg);
  font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { font-size:20px; margin:0 0 4px; }
.meta { color:var(--muted); margin:0 0 12px; word-break:break-all; }
.counts { display:flex; gap:8px; flex-wrap:wrap; margin:12px 0; }
.counts button { border:1px solid var(--line); background:var(--card); color:var(--fg);
  border-radius:6px; padding:6px 10px; font:inherit; cursor:pointer; }
.counts button[aria-pressed="true"] { outline:2px solid var(--fg); }
.wrap { overflow-x:auto; border:1px solid var(--line); border-radius:8px; background:var(--card); }
table { border-collapse:collapse; width:100%; min-width:900px; }
th, td { text-align:left; vertical-align:top; padding:6px 8px;
  border-bottom:1px solid var(--line); }
th { position:sticky; top:0; background:var(--card); font-weight:600; }
.pill { display:inline-block; border-radius:10px; padding:1px 8px; font-weight:600;
  white-space:nowrap; }
.ok { background:var(--ok-bg); color:var(--ok-fg); }
.needs_decision, .multiple_stations { background:var(--nd-bg); color:var(--nd-fg); }
.only_derived { background:var(--od-bg); color:var(--od-fg); }
.missing { background:var(--mi-bg); color:var(--mi-fg); }
ul { margin:0; padding-left:18px; }
.reason { max-width:420px; }
.small { color:var(--muted); font-size:12px; word-break:break-all; }
.path { cursor:copy; }
.path.copied::after { content:" copied"; color:var(--ok-fg); }
"""

_SCRIPT = """
document.querySelectorAll('.path').forEach(function (cell) {
  cell.addEventListener('click', function () {
    if (navigator.clipboard) {
      navigator.clipboard.writeText(cell.dataset.path).then(function () {
        cell.classList.add('copied');
        setTimeout(function () { cell.classList.remove('copied'); }, 1200);
      }).catch(function () {});
    }
  });
});
document.querySelectorAll('.counts button').forEach(function (button) {
  button.addEventListener('click', function () {
    var wanted = button.dataset.status;
    document.querySelectorAll('.counts button').forEach(function (b) {
      b.setAttribute('aria-pressed', b === button ? 'true' : 'false');
    });
    document.querySelectorAll('tbody tr').forEach(function (row) {
      row.hidden = wanted !== 'all' && row.dataset.status !== wanted;
    });
  });
});
"""


def render_html(review: Review, record: Mapping[str, Any]) -> str:
    """A self-contained page: counts, the rule order and the table, status coloured."""
    esc = html.escape
    counts = review.counts()
    buttons = [f'<button data-status="all" aria-pressed="true">all ({len(review.rows)})</button>']
    buttons += [
        f'<button data-status="{status}" aria-pressed="false">'
        f'<span class="pill {status}">{status}</span> {counts[status]}</button>'
        for status in STATUSES
    ]
    body: list[str] = []

    def path_cell(path: str) -> str:
        return (
            f"<div class='small path' title='{esc(path)}' data-path='{esc(path)}'>"
            f"{esc(short_path(path))}</div>"
        )

    for row in action_order(review.rows):
        chosen = (
            f"<strong>{esc(series_name(row.chosen))}</strong>{path_cell(row.chosen['path'])}"
            if row.chosen
            else ""
        )
        alternatives = "".join(
            f"<li>{esc(describe_series(a))}"
            + (" <em>(tied)</em>" if a["manifest_row"] in row.tied else "")
            + (f" <em>(chosen for {esc(a['chosen_for'])})</em>" if a.get("chosen_for") else "")
            + f"{path_cell(a['path'])}</li>"
            for a in row.alternatives()
        )
        body.append(
            f'<tr data-status="{row.status}">'
            f"<td>{esc(row.unit[1])}"
            + (f"<div class='small'>{esc(row.unit[0])}</div>" if row.unit[0] else "")
            + f"</td><td>{esc(row.unit[2])}</td><td>{esc(row.role)}</td>"
            f'<td><span class="pill {row.status}">{row.status}</span></td>'
            f"<td>{chosen}</td><td class='reason'>{esc(row.reason)}</td>"
            f"<td>{'<ul>' + alternatives + '</ul>' if alternatives else ''}</td></tr>"
        )
    roles = ", ".join(esc(r.label) for r in review.roles)
    notes = "".join(f"<p class='meta'>{esc(r.note)}</p>" for r in review.roles if r.note)
    manifest = cast("Mapping[str, Any]", record.get("manifest", {}))
    rules = " → ".join(esc(name) for name in review.rule_order)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Series review</title><style>{_STYLE}</style></head><body>"
        f"<h1>Series review: {roles}</h1>"
        f"<p class='meta'>Manifest {esc(str(manifest.get('path', '')))} (sha256 "
        f"{esc(str(manifest.get('sha256', ''))[:16])}…), rules v{RULE_VERSION}: {rules}. "
        f"Created {esc(str(record.get('created', '')))}.</p>{notes}"
        f"<div class='counts'>{''.join(buttons)}</div>"
        "<div class='wrap'><table><thead><tr><th>Subject</th><th>Session</th><th>Role</th>"
        "<th>Status</th><th>Chosen</th><th>Why</th><th>Alternatives</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
        "<p class='meta'>Nothing is rolled out from this page. Confirm with "
        "confirm_selection, giving an override for every needs_decision and "
        "multiple_stations row. only_derived rows pass as they are, flagged.</p>"
        f"<script>{_SCRIPT}</script></body></html>\n"
    )


# --------------------------------------------------------------------------- #
# Confirmation
# --------------------------------------------------------------------------- #


@dataclass
class Override:
    """A person's decision for one review row (or every session of a subject)."""

    subject_id: str
    role: str
    series: str
    session_id: str = ""
    collection: str = ""

    @classmethod
    def parse(cls, data: Mapping[str, object]) -> Override:
        """Read one override; raises ValueError naming the missing field."""
        missing = [key for key in ("subject_id", "role", "series") if not str(data.get(key, ""))]
        if missing:
            raise ValueError(
                f"override {dict(data)} lacks {missing}; each override needs subject_id, role "
                "and series (a path, series number or series UID, or 'exclude'), optionally "
                "session_id"
            )
        unknown = sorted(set(data) - {"subject_id", "session_id", "role", "series", "collection"})
        if unknown:
            raise ValueError(f"override {dict(data)} has unknown keys {unknown}")
        return cls(
            subject_id=str(data["subject_id"]).strip(),
            role=str(data["role"]).strip(),
            series=str(data["series"]).strip(),
            session_id=str(data.get("session_id", "") or "").strip(),
            collection=str(data.get("collection", "") or "").strip(),
        )


@dataclass
class Confirmation:
    """What :func:`confirm_review` wrote."""

    csv: Path
    record_path: Path
    record: dict[str, Any]
    confirmed: pd.DataFrame


class UnresolvedRowsError(ValueError):
    """Unresolved rows without an override; the message lists them."""

    def __init__(self, rows: list[ReviewRow]) -> None:
        """Keep the rows and build a message a person can act on."""
        self.rows = rows
        lines = []
        for row in rows[:25]:
            options = "; ".join(_series_key(c) for c in row.candidates)
            where = "/".join(part for part in row.unit if part)
            lines.append(f"- {where} {row.role}: {row.reason} [options: {options}]")
        more = f"\n... and {len(rows) - 25} more (see the review CSV)" if len(rows) > 25 else ""
        super().__init__(
            f"not confirmed: {len(rows)} needs_decision / multiple_stations row(s) have no "
            "override. Give each an "
            "override {subject_id, session_id, role, series: <series number, UID or path> | "
            "'exclude'}:\n" + "\n".join(lines) + more
        )


def _matches_series(candidate: Mapping[str, Any], text: str) -> bool:
    wanted = text.strip()
    if wanted and wanted in {candidate.get("series_uid"), candidate.get("path")}:
        return True
    if wanted and str(candidate.get("path", "")).rstrip("/").endswith("/" + wanted.strip("/")):
        return True
    number = _number(wanted)
    return number is not None and candidate.get("series_number") == f"{number:g}"


def _review_record(review_path: Path) -> tuple[Path, str, dict[str, Any]]:
    folder, stem = review_stem(Path(review_path))
    record_path = folder / f"{stem}_review.json"
    if not record_path.is_file():
        raise FileNotFoundError(f"{record_path} not found; re-run review_selection")
    record = cast("dict[str, Any]", json.loads(record_path.read_text(encoding="utf-8")))
    if record.get("kind") != "medmcp-cohort review_selection":
        raise ValueError(f"{record_path} is not a review_selection record")
    return folder, stem, record


def confirm_review(
    review_path: Path,
    overrides: Sequence[Mapping[str, object]] = (),
    *,
    note: str = "",
) -> Confirmation:
    """Apply overrides, refuse while a decision is open, write the confirmed manifest.

    Every call starts from the review as written: pass all overrides each time.

    Args:
        review_path: The ``<name>_review.csv`` (or ``.json`` / ``.html``).
        overrides: ``{subject_id, session_id?, role, series}``; ``series`` is a
            path, series number or series UID of the session, or ``"exclude"``.
            Without ``session_id`` the override must match one session, except
            ``exclude``, which then covers every session of the subject.
        note: Free text recorded with the confirmation (who, why).

    Returns:
        The :class:`Confirmation`.

    Raises:
        UnresolvedRowsError: A ``needs_decision`` or ``multiple_stations`` row has
            no override.
        ValueError: An override names no row or no series of its session, two
            roles of a session got one series, or the review or manifest changed.
    """
    folder, stem, record = _review_record(Path(review_path))
    csv_path = folder / f"{stem}_review.csv"
    recorded_csv = cast("dict[str, Any]", record.get("review_csv") or {})
    if not csv_path.is_file() or sha256_file(csv_path) != recorded_csv.get("sha256"):
        raise ValueError(
            f"{csv_path.name} differs from the review that wrote it (edited by hand?). Changes "
            "go in as overrides; re-run review_selection to start again."
        )
    manifest_info = cast("dict[str, Any]", record["manifest"])
    manifest = Path(str(manifest_info["path"]))
    if not manifest.is_file() or sha256_file(manifest) != manifest_info["sha256"]:
        raise ValueError(
            f"the selection manifest {manifest} changed since the review; re-run review_selection"
        )
    roles = [
        ReviewRole(
            str(r["label"]),
            str(r["given"]),
            *_split_label(str(r["label"])),
            note=str(r.get("note", "")),
        )
        for r in cast("list[dict[str, Any]]", record["roles"])
    ]
    rows = [ReviewRow.from_dict(r) for r in cast("list[dict[str, Any]]", record["rows"])]
    now = datetime.now(tz=UTC).isoformat(timespec="seconds")
    manifest_records = cast("list[dict[str, object]]", load_index(manifest).to_dict("records"))
    session_rows: dict[Unit, list[dict[str, Any]]] = {}
    for position, manifest_record in enumerate(manifest_records):
        session_rows.setdefault(_unit_of(manifest_record), []).append(
            series_facts(manifest_record, position)
        )

    decisions: dict[int, dict[str, Any]] = {}
    applied: list[dict[str, Any]] = []
    for raw in overrides:
        override = Override.parse(raw)
        role = find_role(roles, override.role)
        targets = [
            i
            for i, row in enumerate(rows)
            if row.role == role.label
            and row.unit[1].casefold() == override.subject_id.casefold()
            and (not override.session_id or row.unit[2] == override.session_id)
            and (not override.collection or row.unit[0] == override.collection)
        ]
        if not targets:
            sessions = sorted(
                {r.unit[2] for r in rows if r.unit[1].casefold() == override.subject_id.casefold()}
            )
            raise ValueError(
                f"override for {override.subject_id} {override.session_id or ''} {role.label} "
                "matches no review row"
                + (f"; sessions of this subject: {', '.join(sessions)}" if sessions else "")
            )
        exclude = override.series.lower() == "exclude"
        if not exclude and len(targets) > 1:
            targets = [
                i
                for i in targets
                if any(
                    _matches_series(c, override.series)
                    for c in _session_series(rows, i, session_rows)
                )
            ] or targets
            if len(targets) > 1:
                raise ValueError(
                    f"override for {override.subject_id} {role.label} matches "
                    f"{len(targets)} sessions ({', '.join(rows[i].unit[2] for i in targets)}); "
                    "add session_id"
                )
        for i in targets:
            row = rows[i]
            entry: dict[str, Any] = {
                "collection": row.unit[0],
                "subject_id": row.unit[1],
                "session_id": row.unit[2],
                "role": role.label,
                "series": override.series,
                "status_at_review": row.status,
                "applied_at": now,
            }
            if exclude:
                decisions[i] = {"action": "exclude"}
                entry["action"] = "exclude"
            else:
                pool = _session_series(rows, i, session_rows)
                hits = [c for c in pool if _matches_series(c, override.series)]
                own = {int(c["manifest_row"]) for c in row.candidates}
                if len(hits) > 1 and len([h for h in hits if h["manifest_row"] in own]) == 1:
                    hits = [h for h in hits if h["manifest_row"] in own]
                if len(hits) != 1:
                    listing = "; ".join(_series_key(c) for c in pool)
                    raise ValueError(
                        f"override series {override.series!r} for {row.unit[1]} {row.unit[2]} "
                        f"{role.label} matches {len(hits)} series of the session; give its "
                        f"series number, UID or path. Series of this session: {listing}"
                    )
                pick = hits[0]
                decisions[i] = {"action": "pick", "series": pick}
                entry["action"] = "pick"
                entry["chosen"] = {
                    k: pick[k] for k in ("path", "series_uid", "series_number", "description")
                }
                entry["was"] = (
                    None
                    if row.chosen is None
                    else {k: row.chosen[k] for k in ("path", "series_uid", "series_number")}
                )
            applied.append(entry)

    unresolved = [
        row for i, row in enumerate(rows) if row.status in UNRESOLVED and i not in decisions
    ]
    if unresolved:
        raise UnresolvedRowsError(unresolved)

    frame_raw = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    by_unit: dict[Unit, dict[str, tuple[int, ReviewRow, dict[str, Any] | None, str]]] = {}
    for i, row in enumerate(rows):
        decision = decisions.get(i)
        if decision is None:
            chosen, how = row.chosen, ("rules" if len(row.candidates) > 1 else "only candidate")
        elif decision["action"] == "exclude":
            chosen, how = None, "excluded by override"
        else:
            chosen, how = cast("dict[str, Any]", decision["series"]), "override"
        by_unit.setdefault(row.unit, {})[row.role] = (i, row, chosen, how)

    confirmed_rows: list[dict[str, object]] = []
    excluded: list[dict[str, Any]] = []
    decision_log: list[dict[str, Any]] = []
    for unit, per_role in by_unit.items():
        problems: list[str] = []
        sources: set[str] = set()
        for label, (_, row, chosen, how) in per_role.items():
            decision_log.append(
                {
                    "collection": unit[0],
                    "subject_id": unit[1],
                    "session_id": unit[2],
                    "role": label,
                    "status_at_review": row.status,
                    "decided_by": how,
                    "chosen": None
                    if chosen is None
                    else {k: chosen[k] for k in ("path", "series_uid", "series_number")},
                    "reason": row.reason,
                }
            )
            if chosen is None:
                if how == "excluded by override":
                    problems.append(f"{label} excluded at confirmation")
                    sources.add("override")
                else:
                    problems.append(f"no {label} series")
                    sources.add("review")
        used: dict[int, str] = {}
        for label, (_, _, chosen, _) in per_role.items():
            if chosen is None:
                continue
            if chosen["manifest_row"] in used:
                raise ValueError(
                    f"{'/'.join(p for p in unit if p)}: {series_name(chosen)} is chosen for both "
                    f"{used[chosen['manifest_row']]} and {label}; one series fills one role"
                )
            used[chosen["manifest_row"]] = label
        if problems:
            excluded.append(
                {
                    "collection": unit[0],
                    "subject_id": unit[1],
                    "session_id": unit[2],
                    "reason": "; ".join(problems),
                    "source": " and ".join(sorted(sources)),
                }
            )
            continue
        for role in roles:
            _, _, chosen, how = per_role[role.label]
            assert chosen is not None
            source = cast(
                "dict[str, object]", frame_raw.iloc[int(chosen["manifest_row"])].to_dict()
            )
            confirmed_rows.append(_confirmed_row(source, role, how))

    columns = [*frame_raw.columns, "role", "decided_by", "index_sequence", "index_contrast"]
    columns.append("index_plane")
    confirmed = pd.DataFrame(confirmed_rows, columns=pd.Index(columns))
    _check_core_binding(confirmed, roles)
    warnings = _shared_path_warnings(
        confirmed, cast("dict[str, Any]", record.get("index") or {}), frame_raw
    )
    confirmed_path = folder / f"{stem}_confirmed.csv"
    confirmed.to_csv(confirmed_path, index=False)

    counts_at_review = {s: sum(r.status == s for r in rows) for s in STATUSES}
    n_units = len(by_unit)
    provenance: dict[str, Any] = {
        "kind": "medmcp-cohort confirm_selection",
        "confirmed_at": now,
        "note": note,
        "confirmed_csv": _hashed(confirmed_path),
        "manifest": _hashed(manifest),
        "criteria": cast("dict[str, Any]", record.get("criteria") or {}),
        "index": cast("dict[str, Any]", record.get("index") or {}),
        "index_unchanged_since_review": _unchanged(
            cast("dict[str, Any]", record.get("index") or {})
        ),
        "review": {
            "csv": _hashed(csv_path),
            "record": _hashed(folder / f"{stem}_review.json"),
            "created": record.get("created"),
        },
        "rule_version": record.get("rule_version"),
        "rule_order": record.get("rule_order"),
        "rules": record.get("rules"),
        "roles": record["roles"],
        "core_role_labels": [role.label for role in roles],
        "decisions": decision_log,
        "overrides": applied,
        "excluded": excluded,
        "warnings": warnings,
        "counts": {
            "subject_sessions_reviewed": n_units,
            "subject_sessions_confirmed": n_units - len(excluded),
            "subject_sessions_excluded": len(excluded),
            "series_confirmed": len(confirmed),
            "rows_at_review": counts_at_review,
            "overrides_applied": len(applied),
            "decided_by": {
                how: sum(d["decided_by"] == how for d in decision_log)
                for how in ("rules", "only candidate", "override", "excluded by override")
            },
        },
    }
    provenance_path = folder / f"{stem}_confirmed.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=1, default=str) + "\n", encoding="utf-8"
    )
    return Confirmation(confirmed_path, provenance_path, provenance, confirmed)


def _split_label(label: str) -> tuple[str, str | None, str]:
    return _parse_role_text(label)


def _session_series(
    rows: list[ReviewRow], index: int, session_rows: Mapping[Unit, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Every series of the row's session in the manifest, the row's candidates first."""
    own = {int(c["manifest_row"]) for c in rows[index].candidates}
    pool = list(session_rows.get(rows[index].unit, []))
    return sorted(pool, key=lambda c: int(c["manifest_row"]) not in own)


def _series_key(facts: Mapping[str, Any]) -> str:
    """How to name a series in an override: number, UID and file name."""
    parts = [f"#{facts['series_number']}" if facts.get("series_number") else ""]
    parts.append(f"uid {facts['series_uid']}" if facts.get("series_uid") else "")
    parts.append(f"path {facts['path']}")
    return " ".join(part for part in parts if part) + f" ({facts.get('description', '')})"


def _confirmed_row(source: dict[str, object], role: ReviewRole, how: str) -> dict[str, object]:
    """The manifest row, labelled so the core's role parser binds it to *role* exactly."""
    row = dict(source)
    row["index_sequence"] = source.get("sequence", "")
    row["index_contrast"] = source.get("contrast", "")
    row["index_plane"] = source.get("plane", "")
    row["sequence"] = role.sequence
    if role.contrast is not None:
        row["contrast"] = role.contrast
    if role.plane:
        row["plane"] = role.plane
    row["role"] = role.label
    row["decided_by"] = how
    return row


def _check_core_binding(confirmed: pd.DataFrame, roles: Sequence[ReviewRole]) -> None:
    """Every subject-session has exactly one row per role, as the core binds them."""
    records = cast("list[dict[str, object]]", confirmed.to_dict("records"))
    units: dict[Unit, list[dict[str, object]]] = {}
    for record in records:
        units.setdefault(_unit_of(record), []).append(record)
    for unit, members in units.items():
        for role in roles:
            hits = [m for m in members if core_role_matches(role.label, m)]
            if len(hits) != 1:
                raise RuntimeError(
                    f"internal check failed: {'/'.join(unit)} has {len(hits)} rows for "
                    f"{role.label}; nothing was written"
                )


def _shared_path_warnings(
    confirmed: pd.DataFrame, index_info: Mapping[str, Any], manifest: pd.DataFrame
) -> list[str]:
    """Confirmed series whose path also holds other series (a flat DICOM folder).

    The roll-out hands the tool the path, so a folder with several series in it
    does not say which one was confirmed.
    """
    source = manifest
    index_path = index_info.get("path")
    if index_path and Path(str(index_path)).is_file():
        source = pd.read_csv(str(index_path), dtype=str, keep_default_na=False)
    if "path" not in source.columns or confirmed.empty:
        return []
    per_path = {str(key): int(value) for key, value in source["path"].value_counts().items()}
    warnings: list[str] = []
    for path in sorted(set(confirmed["path"].astype(str))):
        count = per_path.get(path, 1)
        if count > 1:
            warnings.append(
                f"{path} holds {count} series of the index: a tool given this path may read "
                "another series than the confirmed one; split the folder per series first"
            )
    return warnings


def _unchanged(info: Mapping[str, Any]) -> bool | None:
    path, digest = info.get("path"), info.get("sha256")
    if not path or not digest:
        return None
    target = Path(str(path))
    return target.is_file() and sha256_file(target) == digest
