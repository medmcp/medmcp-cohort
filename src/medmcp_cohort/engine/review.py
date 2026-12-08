"""Review and confirm a series selection before a multi-input roll-out.

``select_series`` writes every series that passes the criteria. A pipeline that
reads several inputs (a T1, a T1 with contrast, a FLAIR) needs exactly one series
per input and subject-session, and the core's roll-out skips a subject-session
where a role is absent or present twice. This module closes that gap with a
table a person reads and confirms:

1. :func:`build_review` takes the manifest and the roles and, per subject x
   session x role, **describes** the candidates (slices, thickness, plane,
   coverage along the slice normal, 3D overlap and time gap to each sibling,
   kernel, derived flag, study and series). It decides alone only where nothing
   can be lost: localizers and masks, derived or reformatted copies next to an
   original, the plane or CT kernel the request names, and identical copies of
   one acquisition. Every other row with several candidates is
   ``needs_decision`` (with a *suggestion* from the quality preferences and its
   reason), or ``multiple_stations`` when the candidates cover different parts
   of the body (slabs, stations: their coverage boxes overlap little, in any
   orientation). Quality preferences (``most_slices``, ``full_coverage``,
   ``prefer_3d`` ...) decide only when the caller passes them as ``prefer``.
   Same-day studies of one subject that the index keeps as separate sessions
   are flagged, so a partial study is compared with the full one.
2. The review is written as a DRAFT (``<name>_review_DRAFT.csv/.json/.html``).
   :func:`confirm_review` applies the person's overrides (a series,
   ``suggested`` or ``exclude``), refuses while a ``needs_decision`` or
   ``multiple_stations`` row is unresolved, and writes the final list: a
   manifest with exactly one row per role per subject-session, in the shape the
   core's ``runs_from_selection`` reads, plus a confirmation record with the
   hashes of every file the decision rests on. Only that list is final; the
   cohort tools refuse a draft (:mod:`medmcp_cohort.engine.drafts`).

Nothing here reads an image: everything comes from the series index columns.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import pandas as pd

from medmcp_cohort.engine.dataset_index import natural_key
from medmcp_cohort.engine.dataset_query import (
    FILTER_NAMES,
    PLANES,
    load_index,
    parse_requirement,
    removal_reasons,
    split_alternatives,
)
from medmcp_cohort.engine.drafts import DRAFT_SUFFIXES, LEGACY_REVIEW_SUFFIXES, REVIEW_KIND
from medmcp_cohort.engine.laterality import BOTH, LEFT, RIGHT, combined_side, name_side
from medmcp_cohort.engine.series_rules import normalise as normalise_text
from medmcp_cohort.engine.session_copies import (
    PROJECTION_SEQUENCE,
    no_cross_sectional_units,
    repository_copies,
    unit_of,
)
from medmcp_cohort.engine.written import record_written

#: Bump when a rule's meaning changes; recorded in every review and confirmation.
RULE_VERSION: Final = "6"

#: The MedMCP core's confirmation-record format (medmcp#179, ``docs/rollout.md``):
#: a record carrying ``CONFIRMATION_MARKER: CONFIRMATION_VERSION`` with
#: ``confirmed_csv.sha256`` is what the core binds a confirmed roll-out to.
CONFIRMATION_MARKER: Final = "medmcp_selection_confirmation"
CONFIRMATION_VERSION: Final = 1
#: This stack's own name for its records (``kind``); cores before 0.8 read it.
CONFIRMATION_KIND: Final = "medmcp-cohort confirm_selection"


def is_confirmation_record(record: Mapping[str, Any]) -> bool:
    """Whether *record* is a confirmation record: the core's marker, or an older cohort one."""
    return (
        record.get(CONFIRMATION_MARKER) == CONFIRMATION_VERSION
        or record.get("kind") == CONFIRMATION_KIND
    )


def confirmed_role_labels(record: Mapping[str, Any]) -> list[str]:
    """The role labels of a confirmation record (``core_role_labels`` in older records)."""
    labels = record.get("role_labels", record.get("core_role_labels")) or []
    return [str(label) for label in cast("list[object]", labels)]


#: Rules that always run, in this order: they decide only where nothing is lost.
AUTO_RULES: Final[dict[str, str]] = {
    "unenhanced_for_plain_role": (
        "T1: a T1 role without a contrast state ('T1', not 'T1+contrast') does not take a "
        "contrast-enhanced series when the session has one that is not (unenhanced or of "
        "unknown contrast); when only contrast-enhanced series are left the row is "
        "needs_decision. Other roles (FLAIR, T2, CT ...) are not affected"
    ),
    "drop_localizers_derived": (
        "drop localizers and masks; drop derived or reformatted series when an original "
        "exists (when every candidate is derived the row is only_derived)"
    ),
    "requested_plane": (
        "keep the plane the selection criteria asked for (the first listed plane that "
        "a candidate has)"
    ),
    "requested_kernel": (
        "CT: keep the reconstruction kernel the role names ('CT@axial soft-tissue' keeps "
        "ST / soft / standard / B30-B4x over LG / lung / bone / sharp); without a kernel in "
        "the role, candidates of different kernels stop as needs_decision"
    ),
    "identical_copies": (
        "the same acquisition stored more than once (same series number, acquisition "
        "time and geometry, other series UID or description) counts once"
    ),
}
#: Rules that always run after them and stop with a status for the person.
STOP_RULES: Final[dict[str, str]] = {
    "complementary_series": (
        "stop when candidates differ only in a phase-encoding direction (AP/PA/RL/LR) or "
        "b-value (a b0 series next to its b1500 series): they belong together, they are not "
        "alternatives"
    ),
    "same_station": (
        "stop when the candidates cover different parts of the body (slabs or stations, in "
        "any orientation: their coverage boxes overlap less than 80 % of the shorter span on "
        "some axis, e.g. C-, T- and L-spine, left and right breast slabs): multiple_stations"
    ),
}
#: Quality preferences: they decide only when passed as ``prefer`` (in that order);
#: otherwise :data:`SUGGESTION_ORDER` only makes a suggestion, shown with its reason.
PREFERENCES: Final[dict[str, str]] = {
    "full_coverage": (
        "drop candidates covering less than 50 % of the largest extent along the slice "
        "normal (add-on, partial or needle-check series); a pick under 80 % of it still "
        "needs a decision"
    ),
    "most_slices": "prefer the series with the most images (slices)",
    "prefer_3d": "prefer 3D acquisitions (MRAcquisitionType, else isotropic spacing) over 2D",
    "thinnest_slices": "prefer the thinnest slices",
    "highest_inplane_resolution": "prefer the smallest in-plane voxel area",
    "latest_series": (
        "prefer the latest series of the session (highest series number, else latest "
        "acquisition time)"
    ),
    "earliest_series": (
        "prefer the earliest series of the session (lowest series number, else earliest "
        "acquisition time)"
    ),
    "run:<n>": (
        "prefer run <n> ('take run-01' is run:1): the BIDS run entity of the file name "
        "(run-01, run-02), else the n-th candidate in series-number order"
    ),
}
#: ``run:<n>``: the run the user named.
_RUN_PREFERENCE = re.compile(r"^run:(\d{1,3})$")
#: What the ``rank_by`` argument does (a value from an external table).
RANK_BY_TEXT: Final = (
    "rank_by={'table': <CSV/TSV path>, 'column': <numeric column, e.g. 'cnr'>, 'order': "
    "'max' | 'min', 'join': ['subject', 'session', 'run'] or ['file']}: prefer the candidate "
    "with the largest (smallest) value of that column, matched to each candidate by "
    "subject / session / run (columns subject_id / session_id / run_id, sub / ses / run, "
    "participant_id ...) or by file name (bids_name, file, filename, path); "
    "'session=ses_col' names a table column explicitly"
)
#: The preferences behind a suggestion, in order.
SUGGESTION_ORDER: Final[tuple[str, ...]] = (
    "full_coverage",
    "prefer_3d",
    "thinnest_slices",
    "highest_inplane_resolution",
    "latest_series",
)
#: Every rule with what it does.
RULES: Final[dict[str, str]] = {**AUTO_RULES, **STOP_RULES, **PREFERENCES}


def rule_text(name: str) -> str:
    """What a rule does (``run:2`` included)."""
    if name == "rank_by":
        return RANK_BY_TEXT
    run = _RUN_PREFERENCE.match(name)
    if run is not None:
        return PREFERENCES["run:<n>"].replace("<n>", run.group(1))
    return RULES[name]


#: The rules every review applies, in order (preferences only when passed).
DEFAULT_RULE_ORDER: Final[tuple[str, ...]] = (*AUTO_RULES, *STOP_RULES)
#: Rules that run even when one candidate is left.
_SINGLE_CANDIDATE_RULES: Final = frozenset({"unenhanced_for_plain_role", "drop_localizers_derived"})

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
#: Two series cover one part of the body when, on every axis, this share of the
#: shorter of their two spans lies within the other.
STATION_OVERLAP: Final = 0.8
#: A candidate below this share of the largest through-plane extent is partial.
COVERAGE_SHARE: Final = 0.5
#: A pick below this share of the largest candidate's extent is not taken by the
#: rules: a 52 mm needle-guidance series once beat the 100 mm diagnostic scan.
FULL_COVERAGE_SHARE: Final = 0.8
#: A pick below this share of every candidate's extent (derived ones included) is flagged.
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
_B_VALUE = re.compile(r"^b ?(\d{1,4})s?$")
#: Acquisition details that differ between the b0 and the b-value series of one
#: protocol and say nothing about which is which (``..._B1500_BW1672``).
_COMPLEMENT_NOISE = re.compile(r"(?<![a-z0-9])bw ?\d+(?![a-z0-9])")
#: Kernel words in a role, and the kernel class they ask for.
_ROLE_KERNELS: Final = (
    (
        "soft-tissue",
        re.compile(
            r"(?<![a-z])(?:soft[- ]?tissue|soft|weichteil\w*|mediastin\w*|standard)"
            r"(?: kernel)?(?![a-z])",
            re.IGNORECASE,
        ),
    ),
    ("lung", re.compile(r"(?<![a-z])(?:lung|pulmonary)(?: kernel)?(?![a-z])", re.IGNORECASE)),
    ("bone", re.compile(r"(?<![a-z])(?:bone|osseous)(?: kernel)?(?![a-z])", re.IGNORECASE)),
)
#: Kernel words in a CT series description.
_SERIES_KERNELS: Final = (
    ("lung", re.compile(r"(?<![a-z0-9])(?:lg|lung|lungs|pulmo\w*)(?![a-z])")),
    ("bone", re.compile(r"(?<![a-z0-9])(?:bone\w*|osseous|knochen)(?![a-z])")),
    (
        "soft-tissue",
        re.compile(
            r"(?<![a-z0-9])(?:st|soft|soft tissue|standard|stnd|std|weichteil\w*|mediastin\w*"
            r"|abd|abdomen)(?![a-z])"
        ),
    ),
)
#: Siemens / Canon style kernel codes: B30f, Br40, Bf39f, I31f, Qr40 (soft below 50).
_KERNEL_CODE = re.compile(r"^(?:b|br|bf|bl|bv|i|q|qr|hr)(\d{2})[a-z]?\d?$")
_SOFT_KERNEL_NAMES: Final = frozenset({"standard", "soft", "stnd", "std", "detail", "smooth"})
_SHARP_KERNEL_NAMES: Final = frozenset({"lung", "bone", "boneplus", "bone plus", "edge", "sharp"})
_VENOUS = re.compile(r"(?<![a-z])(?:mrv|venogra\w*|venous|tof ?v|pc ?v)(?![a-z])")
_ARTERIAL = re.compile(r"(?<![a-z0-9])(?:\d?d?tof|mra|cow|arterial)(?![a-z])")

#: First column of every review CSV row: the file is a draft until confirmed.
DRAFT_STATUS: Final = "DRAFT - not confirmed; confirm_selection writes the final list"

REVIEW_COLUMNS: Final = (
    "draft_status",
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
    "suggested_series_number",
    "suggestion",
    "candidates",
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
        kernel: CT reconstruction kernel the role asks for (``soft-tissue``,
            ``lung``, ``bone``), or empty. Not part of the label: the core
            binds by sequence, contrast and plane.
    """

    label: str
    given: str
    sequence: str
    contrast: str | None
    plane: str
    note: str = ""
    kernel: str = ""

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


def _role_kernel(item: str | Sequence[str]) -> tuple[str | list[str], str]:
    """Take kernel words (``soft-tissue``, ``lung``, ``bone``) out of a role's text."""
    parts = [item] if isinstance(item, str) else [str(part) for part in item]
    found: set[str] = set()
    cleaned: list[str] = []
    for part in parts:
        text = part
        for kernel, pattern in _ROLE_KERNELS:
            if pattern.search(text):
                found.add(kernel)
                text = pattern.sub(" ", text)
        cleaned.append(re.sub(r"\s+", " ", re.sub(r"\s*@\s*", "@", text)).strip(" @"))
    if len(found) > 1:
        raise ValueError(
            f"role {item!r} names several kernels ({', '.join(sorted(found))}); one role takes "
            "one series, so name one kernel"
        )
    kernel = next(iter(found)) if found else ""
    return (cleaned[0] if isinstance(item, str) else cleaned), kernel


def kernel_class(row: Mapping[str, object]) -> str:
    """``soft-tissue``, ``lung``, ``bone`` or ``sharp`` for a CT series, else empty.

    The description's words decide first (``AXIAL ST 3.0``, ``AXIAL LG 2.0``),
    then the ConvolutionKernel the index recorded in the sequence evidence.
    """
    if str(row.get("sequence", "")) != "CT":
        return ""
    text = normalise_text(str(row.get("series_description", "")))
    for kernel, pattern in _SERIES_KERNELS:
        if pattern.search(text):
            return kernel
    match = re.search(r"kernel ([^,;]+)", str(row.get("sequence_evidence", "")))
    if match is None:
        return ""
    name = match.group(1).strip().lower()
    if name in _SOFT_KERNEL_NAMES:
        return "soft-tissue"
    if name in _SHARP_KERNEL_NAMES:
        return {"lung": "lung", "bone": "bone", "boneplus": "bone", "bone plus": "bone"}.get(
            name, "sharp"
        )
    code = _KERNEL_CODE.match(name.replace(" ", ""))
    if code is not None:
        return "soft-tissue" if int(code.group(1)) < 50 else "sharp"
    return ""


def _kernel_fits(wanted: str, found: str) -> bool:
    return found == wanted or (found == "sharp" and wanted in {"lung", "bone"})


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
    kernels: list[str] = []
    for item in roles:
        raw = " | ".join(split_alternatives(item)) if isinstance(item, (list, tuple)) else item
        text, kernel = _role_kernel(item)
        sequence, contrast, plane = _parse_role_text(text)
        if kernel and sequence != "CT":
            raise ValueError(
                f"role {raw!r} names a {kernel} kernel, but kernels exist for CT only "
                "(e.g. 'CT@axial soft-tissue')"
            )
        parsed.append((str(raw).strip(), sequence, contrast, plane))
        kernels.append(kernel)
    out: list[ReviewRole] = []
    for (raw, sequence, contrast, plane), kernel in zip(parsed, kernels, strict=True):
        note = (
            f"'{raw}' read as {_role_label(sequence, contrast, plane)} with the {kernel} kernel "
            "preferred"
            if kernel
            else ""
        )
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
                note = note or (
                    f"'{raw}' read as {_role_label(sequence, contrast, plane)} because "
                    f"{_role_label(sequence, _OPPOSITE[contrast], plane)} is also a role"
                )
        out.append(
            ReviewRole(
                _role_label(sequence, contrast, plane),
                raw,
                sequence,
                contrast,
                plane,
                note,
                kernel,
            )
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
        "laterality": str(row.get("laterality", "") or ""),
        "laterality_conflict": str(row.get("laterality_conflict", "") or ""),
        "kernel": kernel_class(row),
        "study_uid": str(row.get("study_uid", "")),
        "session_date": str(row.get("session_date", "")),
        "study_description": str(row.get("study_description", "") or ""),
        "name_entities": "_".join(
            f"{key}-{value}"
            for key, value in bids_entities(row).items()
            if key not in {"sub", "ses"}
        ),
    }


def series_name(facts: Mapping[str, Any]) -> str:
    """``#7 'T1 MPRAGE'``: the series number and description, or the file name.

    BIDS entities that tell repeats apart (``run-02``, ``acq-coronal``) follow
    the description.
    """
    number = f"#{facts['series_number']} " if facts.get("series_number") else ""
    described = str(facts.get("description", "")).strip()
    if not described:
        return number + Path(str(facts.get("path", ""))).name
    entities = str(facts.get("name_entities", "") or "")
    return number + f"'{described}'" + (f" ({entities})" if entities else "")


def describe_series(facts: Mapping[str, Any]) -> str:
    """One line with every fact a reader compares candidates by."""
    dimension = facts["dimension"] + (
        f" ({facts['dimension_source']})" if facts.get("dimension_source") else ""
    )
    parts = [
        series_name(facts),
        f"{facts['n_slices']} slices" if facts.get("n_slices") else "slices ?",
        f"{_fmt(facts.get('slice_thickness_mm'), ' mm')} thick",
        facts.get("plane") or "plane ?",
        f"covers {facts['coverage_mm']:.0f} mm along the slice normal"
        if facts.get("coverage_mm")
        else "coverage ?",
        dimension,
        f"in-plane {facts['inplane_mm']} mm" if facts.get("inplane_mm") else "in-plane ?",
        "derived/reformatted" if facts.get("derived") else "original",
        f"contrast {facts.get('contrast') or '?'}",
        f"acquired {facts['acquisition_time']}" if facts.get("acquisition_time") else "time ?",
    ]
    if facts.get("kernel"):
        parts.append(f"kernel {facts['kernel']}")
    for sibling in cast("list[dict[str, Any]]", facts.get("siblings") or []):
        relation = [
            f"overlap {sibling['overlap']:.0%}" if sibling.get("overlap") is not None else "",
            f"{sibling['time_gap_min']:+g} min" if sibling.get("time_gap_min") is not None else "",
        ]
        if any(relation):
            parts.append(f"vs {sibling['series']}: " + ", ".join(r for r in relation if r))
    if facts.get("rank_value") is not None:
        parts.append(f"ranked value {facts['rank_value']:g}")
    if facts.get("coverage_flag"):
        parts.append(f"coverage? {facts['coverage_flag']}")
    side = str(facts.get("laterality", "") or "")
    if side in {"left", "right"} or (side == "both sides" and facts.get("show_side")):
        parts.append(side if side == "both sides" else f"{side} side")
    if facts.get("laterality_conflict"):
        parts.append(f"side? {facts['laterality_conflict']}")
    if facts.get("study_description"):
        parts.append(f"study '{facts['study_description']}'")
    if facts.get("study_uid"):
        parts.append(f"study {facts['study_uid']}")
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


#: Patient axis (DICOM LPS / NIfTI RAS: x left-right, y front-back, z head-foot)
#: that the slice normal of each plane runs along.
_NORMAL_AXIS: Final = {"sagittal": 0, "coronal": 1, "axial": 2}


def _box(row: Mapping[str, object]) -> tuple[np.ndarray, np.ndarray] | None:
    """The patient-space box a series covers, as ``(low, high)`` corners in LPS mm.

    Built from the index alone: the centre of the slice positions, the coverage
    along the slice normal (:func:`_through_extent`) on the axis of the plane
    (``plane_nearest`` for oblique slices), and the field of view (matrix x
    pixel spacing) in the image plane. DICOM rows run along the vertical image
    axis (z for sagittal and coronal, y for axial), columns along the other. For
    NIfTI, whose matrix order does not say which in-plane axis is which, both
    in-plane spans take the larger field of view, and RAS is turned into LPS.
    None when the centre, the plane or a size is unknown.
    """
    centre = _centre(row)
    plane = str(row.get("plane", ""))
    if plane not in _NORMAL_AXIS:
        plane = str(row.get("plane_nearest", ""))
    normal = _through_extent(row)
    rows_text, _, columns_text = str(row.get("matrix", "")).partition("x")
    rows_px, columns_px = _number(rows_text), _number(columns_text)
    row_mm, column_mm = _number(row.get("voxel_y_mm")), _number(row.get("voxel_x_mm"))
    if (
        centre is None
        or plane not in _NORMAL_AXIS
        or normal is None
        or None in (rows_px, columns_px, row_mm, column_mm)
    ):
        return None
    height = cast("float", rows_px) * cast("float", row_mm)
    width = cast("float", columns_px) * cast("float", column_mm)
    size = np.zeros(3)
    axis = _NORMAL_AXIS[plane]
    size[axis] = normal
    point = np.asarray(centre, dtype=float)
    if str(row.get("input_kind", "")) == "dicom":
        vertical, horizontal = {0: (2, 1), 1: (2, 0), 2: (1, 0)}[axis]
        size[vertical], size[horizontal] = height, width
    else:
        for other in {0, 1, 2} - {axis}:
            size[other] = max(height, width)
        point[:2] = -point[:2]
    if not bool(np.all(size > 0)):
        return None
    return point - size / 2, point + size / 2


def overlap_share(a: Mapping[str, object], b: Mapping[str, object]) -> float | None:
    """How far two series cover the same part of the body, from 0 to 1.

    On each patient axis, the share of the shorter of the two spans that lies
    within the other; the smallest of the three. 1 means one box lies within
    the other on every axis (a repeat, a partial series inside the full one, an
    axial and a sagittal series of one region); 0 means they do not touch on
    some axis (left and right breast slabs, C- and L-spine). None without boxes.
    """
    first, second = _box(a), _box(b)
    if first is None or second is None:
        return None
    (a_low, a_high), (b_low, b_high) = first, second
    overlap = np.clip(np.minimum(a_high, b_high) - np.maximum(a_low, b_low), 0.0, None)
    shorter = np.minimum(a_high - a_low, b_high - b_low)
    return round(float(np.min(overlap / shorter)), 2)


def _seconds(row: Mapping[str, object]) -> float | None:
    """The acquisition time of day in seconds, or None."""
    match = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})", str(row.get("acquisition_time", "")))
    if match is None:
        return None
    hours, minutes, seconds = (int(part) for part in match.groups())
    return float(hours * 3600 + minutes * 60 + seconds)


def _relate(candidates: Sequence[_Candidate]) -> None:
    """Add each candidate's overlap and time gap to every other candidate (``siblings``).

    When any candidate lies on one side of the body, every candidate shows its side.
    """
    if len(candidates) < 2:
        return
    if any(
        c.facts.get("laterality") in {"left", "right"} or c.facts.get("laterality_conflict")
        for c in candidates
    ):
        for candidate in candidates:
            candidate.facts["show_side"] = True
    for candidate in candidates:
        own = _seconds(candidate.row)
        same_day = str(candidate.row.get("session_date", ""))
        siblings: list[dict[str, Any]] = []
        for other in candidates:
            if other is candidate:
                continue
            theirs = _seconds(other.row)
            comparable = same_day == str(other.row.get("session_date", ""))
            siblings.append(
                {
                    "series": series_name(other.facts),
                    "manifest_row": other.facts["manifest_row"],
                    "overlap": overlap_share(candidate.row, other.row),
                    "time_gap_min": None
                    if own is None or theirs is None or not comparable
                    else round((own - theirs) / 60.0, 1),
                }
            )
        candidate.facts["siblings"] = siblings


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
    """Candidates grouped by the part of the body they cover, in 3D and any orientation.

    Two candidates are one part when their coverage boxes overlap at least
    :data:`STATION_OVERLAP` (:func:`overlap_share`); without boxes for all of
    them, when their centres lie within :data:`REGION_DISTANCE_MM`.
    """
    boxes = [_box(c.row) for c in candidates]
    centres = [_centre(c.row) for c in candidates]
    if all(box is not None for box in boxes):

        def together(i: int, j: int) -> bool:
            share = overlap_share(candidates[i].row, candidates[j].row)
            return share is not None and share >= STATION_OVERLAP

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


def _side_of(group: Sequence[_Candidate]) -> str:
    """`` (left side)`` for a part on one side of the body, with a name conflict; or empty."""
    side = combined_side([dict(c.row) for c in group])
    if side not in {LEFT, RIGHT}:
        return ""
    clash = next(
        (str(c.row.get("laterality_conflict")) for c in group if c.row.get("laterality_conflict")),
        "",
    )
    said = re.match(r"the (name|header)\b.*? says ([a-z ]+?),", clash)
    return f" ({side} side" + (f"; the {said[1]} says {said[2]}" if said else "") + ")"


def _complement_stem(description: str) -> tuple[str, frozenset[str]]:
    text = _COMPLEMENT_NOISE.sub(" ", normalise_text(description))
    tokens = frozenset(m.group(0).replace(" ", "") for m in _COMPLEMENT_TOKENS.finditer(text))
    stem = _COMPLEMENT_TOKENS.sub(" ", text).split()
    return " ".join(stem), tokens


@dataclass
class _RuleContext:
    planes: list[str]
    kernel: str = ""
    rank: RankTable | None = None
    #: The role is a T1 role that names no contrast state (``"T1"``).
    plain_t1: bool = False
    #: The role's label, for the sentence of ``unenhanced_for_plain_role``.
    role_label: str = ""


def _plain_t1(role: ReviewRole) -> bool:
    """A T1 role without a contrast state: a bare "T1" means the native T1.

    Only T1: pre vs post contrast is the meaningful distinction there. Other
    sequences keep any contrast state; their contrast flag is often inherited from
    the study (a FLAIR of a study with a contrast agent in its header), and "CT"
    says nothing about the phase.
    """
    return role.contrast is None and set(role.sequences) == {"T1"}


def _unenhanced_rule(
    rule: str, candidates: list[_Candidate], context: _RuleContext
) -> _RuleOutcome:
    """Drop contrast-enhanced series for a T1 role that names no contrast state."""
    if not context.plain_t1:
        return _RuleOutcome(candidates)
    enhanced = [c for c in candidates if c.facts["contrast"] == "yes"]
    if not enhanced:
        return _RuleOutcome(candidates)
    rest = [c for c in candidates if c not in enhanced]
    if rest:
        return _RuleOutcome(
            *_narrow(
                rule,
                candidates,
                rest,
                "not contrast-enhanced",
                f"contrast-enhanced; the role {context.role_label} names no contrast",
            )
        )
    label = context.role_label
    return _RuleOutcome(
        candidates,
        f"{rule}: only contrast-enhanced series ({_names(enhanced)}) for {label}, which "
        f"names no contrast: take it, or make the role '{label}+contrast' if the pipeline "
        "wants the contrast-enhanced scan",
        stop="needs_decision",
    )


@dataclass
class _RuleOutcome:
    kept: list[_Candidate]
    sentence: str = ""
    stop: Status | None = None
    only_derived: bool = False


def _kernel_rule(rule: str, candidates: list[_Candidate], context: _RuleContext) -> _RuleOutcome:
    """Keep the CT kernel the role names, or stop when kernels differ and none is named."""
    classes = {id(c): kernel_class(c.row) for c in candidates}
    if context.kernel:
        kept = [c for c in candidates if _kernel_fits(context.kernel, classes[id(c)])]
        if not kept:
            kept = [c for c in candidates if not classes[id(c)]]
        return _RuleOutcome(
            *_narrow(
                rule,
                candidates,
                kept,
                f"{context.kernel} kernel, as the role asks",
                "another reconstruction kernel",
            )
        )
    groups: dict[str, list[_Candidate]] = {}
    for candidate in candidates:
        if classes[id(candidate)]:
            groups.setdefault(classes[id(candidate)], []).append(candidate)
    soft = "soft-tissue" in groups
    if not soft or len(groups) < 2:
        return _RuleOutcome(candidates)
    listed = "; ".join(f"{kernel}: {_names(members)}" for kernel, members in groups.items())
    return _RuleOutcome(
        candidates,
        f"{rule}: the candidates are reconstructions with different kernels ({listed}); no "
        "rule ranks a kernel without being told which one the pipeline needs. Name it in the "
        "role (e.g. 'CT@axial soft-tissue' or 'CT@axial lung') or pick one",
        stop="needs_decision",
    )


def _apply_rule(rule: str, candidates: list[_Candidate], context: _RuleContext) -> _RuleOutcome:
    """Apply one rule to the candidates; an empty sentence means it had no effect."""
    if rule == "unenhanced_for_plain_role":
        return _unenhanced_rule(rule, candidates, context)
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
    if rule == "requested_kernel":
        return _kernel_rule(rule, candidates, context)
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
                b_values = sorted(
                    {
                        int(found.group(1))
                        for tokens in token_sets
                        for token in tokens
                        if (found := _B_VALUE.match(token)) is not None
                    }
                )
                if len(b_values) > 1 and b_values[0] <= 50:
                    what = (
                        f"{_names(members)} are one diffusion protocol split by b-value "
                        f"(b{' + b'.join(map(str, b_values))}): the b0 reference and the "
                        "diffusion-weighted series are used together, they are not "
                        "alternatives; a pipeline taking one DWI input needs them merged"
                    )
                else:
                    what = (
                        f"complementary_pair? {_names(members)} differ only in phase-encoding "
                        "direction or b-value, so they may belong together (distortion "
                        "correction, b0 + b-value) rather than be alternatives"
                    )
                return _RuleOutcome(candidates, f"{rule}: {what}", stop="needs_decision")
        return _RuleOutcome(candidates)
    if rule == "same_station":
        stations = _stations(candidates)
        if len(stations) < 2:
            return _RuleOutcome(candidates)
        listed = "; ".join(_names(group) + _side_of(group) for group in stations)
        together = combined_side([dict(c.row) for c in candidates])
        sides = (
            f" Together they cover {together}"
            + (" (each part covers one side)" if together == BOTH else "")
            + "."
            if together and any(_side_of(group) for group in stations)
            else ""
        )
        return _RuleOutcome(
            candidates,
            f"{rule}: the candidates cover {len(stations)} different parts of the body "
            f"(slabs or stations; their coverage boxes overlap less than {STATION_OVERLAP:.0%}): "
            f"{listed}.{sides} They are not alternatives: pick the part the pipeline needs, or "
            "run a one-input pipeline over every part from the select_series manifest",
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
    if rule == "most_slices":
        return _RuleOutcome(
            *_best_by(
                rule,
                candidates,
                lambda row: _number(row.get("n_slices")),
                digits=0,
                smaller=False,
                unit="",
                what="images",
            )
        )
    if (run := _RUN_PREFERENCE.match(rule)) is not None:
        return _RuleOutcome(*_by_run(rule, candidates, int(run.group(1))))
    if rule == "rank_by":
        if context.rank is None:
            return _RuleOutcome(candidates)
        return _RuleOutcome(*context.rank.best(candidates))
    if rule == "earliest_series":
        return _RuleOutcome(*_by_series_order(rule, candidates, latest=False))
    if rule == "latest_series":
        return _RuleOutcome(*_by_series_order(rule, candidates, latest=True))
    raise ValueError(f"unknown rule {rule!r}")  # validated before; kept for safety


def _by_series_order(
    rule: str, candidates: list[_Candidate], *, latest: bool
) -> tuple[list[_Candidate], str]:
    """Keep the latest (or earliest) series: by series number, else acquisition time."""
    numbers = [_number(c.row.get("series_number")) for c in candidates]
    if all(n is not None for n in numbers) and len(set(numbers)) > 1:
        return _best_by(
            rule,
            candidates,
            _series_number_value,
            digits=0,
            smaller=not latest,
            unit="",
            what="series number",
        )
    times = [str(c.row.get("acquisition_time", "")) for c in candidates]
    if all(times) and len(set(times)) > 1:
        wanted = max(times) if latest else min(times)
        kept = [c for c in candidates if str(c.row.get("acquisition_time", "")) == wanted]
        return _narrow(
            rule,
            candidates,
            kept,
            f"acquired {wanted}",
            f"acquired {'earlier' if latest else 'later'} in the session",
        )
    return candidates, ""


#: BIDS entities of a file name: ``sub-01_ses-2_acq-mprage_run-02_T1w``.
_ENTITY = re.compile(r"(?:^|_)([a-zA-Z]+)-([a-zA-Z0-9]+)(?=_|$)")
#: Index columns another index version may carry for a BIDS entity.
_ENTITY_COLUMNS: Final = {"run": ("bids_run", "run"), "acq": ("bids_acq", "acq")}


def _file_stem(path: str) -> str:
    name = Path(str(path)).name
    for suffix in (".nii.gz", ".nii", ".json", ".dcm", ".gz", ".csv"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def bids_entities(row: Mapping[str, object]) -> dict[str, str]:
    """The BIDS entities of a series' file name (``run``, ``acq``, ``inv`` ...).

    Index columns for an entity (``bids_run``, ``bids_acq``), when the index has
    them, win over the file name.
    """
    stem = _file_stem(str(row.get("path", "")))
    found = {key.lower(): value for key, value in _ENTITY.findall(stem)}
    for entity, columns in _ENTITY_COLUMNS.items():
        for column in columns:
            value = str(row.get(column, "") or "").strip()
            if value and value.lower() not in {"nan", "none"}:
                found[entity] = value.removeprefix(f"{entity}-")
                break
    return found


def _run_number(row: Mapping[str, object]) -> int | None:
    value = bids_entities(row).get("run", "")
    return int(value) if value.isdigit() else None


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _by_run(rule: str, candidates: list[_Candidate], wanted: int) -> tuple[list[_Candidate], str]:
    """Keep run *wanted*: the BIDS run entity, else the n-th by series number."""
    runs = {id(c): _run_number(c.row) for c in candidates}
    if any(v is not None for v in runs.values()):
        kept = [c for c in candidates if runs[id(c)] == wanted]
        others = sorted({f"run-{v:02d}" for v in runs.values() if v is not None and v != wanted})
        return _narrow(
            rule,
            candidates,
            kept,
            f"run-{wanted:02d}, as asked",
            ", ".join(others) or "no run entity",
        )
    numbers = [_series_number_value(c.row) for c in candidates]
    if all(n is not None for n in numbers) and len(set(numbers)) == len(numbers):
        ordered = sorted(candidates, key=lambda c: cast("float", _series_number_value(c.row)))
        if wanted <= len(ordered):
            return _narrow(
                rule,
                candidates,
                [ordered[wanted - 1]],
                f"the {_ordinal(wanted)} by series number, as asked",
                "the other repeats",
            )
    return candidates, ""


#: Table columns that hold each join key, in the order they are looked for.
_JOIN_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "subject": ("subject_id", "subject", "participant_id", "participant", "sub", "patient_id"),
    "session": ("session_id", "session", "ses", "visit"),
    "run": ("run_id", "run"),
    "file": ("bids_name", "file", "filename", "file_name", "path", "image"),
}
_JOIN_PREFIX: Final = {"subject": "sub-", "session": "ses-", "run": "run-"}


def _join_value(key: str, value: object) -> str:
    """A join value without its BIDS prefix or leading zeros: ``sub-01`` matches ``1``."""
    text = str(value or "").strip()
    if key == "file":
        return _file_stem(text).lower()
    text = text.lower().removeprefix(_JOIN_PREFIX[key])
    return str(int(text)) if text.isdigit() else text


@dataclass
class RankTable:
    """``rank_by``: a value from an external table that ranks candidates (max or min)."""

    path: Path
    column: str
    order: Literal["max", "min"]
    join: list[tuple[str, str]]
    values: dict[tuple[str, ...], float]

    @classmethod
    def load(cls, spec: Mapping[str, Any]) -> RankTable:
        """Read the table and index its column by the join keys.

        Raises:
            ValueError: A missing file or column, an unknown join key, or table
                rows whose join keys repeat with different values.
        """
        unknown = sorted(set(spec) - {"table", "column", "order", "join"})
        if unknown:
            raise ValueError(f"rank_by has unknown keys {unknown}; {RANK_BY_TEXT}")
        path = Path(str(spec.get("table", "") or ""))
        if not path.is_file():
            raise ValueError(f"rank_by table {path} not found; {RANK_BY_TEXT}")
        column = str(spec.get("column", "") or "").strip()
        order = str(spec.get("order", "max") or "max").strip().lower()
        if order not in {"max", "min"}:
            raise ValueError(f"rank_by order must be 'max' or 'min', not {order!r}")
        sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
        table = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        columns = [str(c) for c in table.columns]
        listing = ", ".join(columns[:40])
        if column not in columns:
            raise ValueError(f"rank_by column {column!r} is not in {path.name}; columns: {listing}")
        lower = {c.lower(): c for c in columns}
        raw_join: object = spec.get("join") or []
        items = (
            [raw_join]
            if isinstance(raw_join, str)
            else [str(item) for item in cast("list[object]", raw_join)]
        )
        if not items:
            if any(name in lower for name in _JOIN_COLUMNS["file"][:4]):
                items = ["file"]
            else:
                items = [
                    key
                    for key in ("subject", "session", "run")
                    if any(name in lower for name in _JOIN_COLUMNS[key])
                ]
        join: list[tuple[str, str]] = []
        for item in items:
            key, _, named = item.partition("=")
            key = key.strip().lower()
            if key not in _JOIN_COLUMNS:
                raise ValueError(
                    f"rank_by join key {key!r} unknown; use {', '.join(_JOIN_COLUMNS)} "
                    "(or 'key=<table column>')"
                )
            found = named.strip() or next(
                (lower[name] for name in _JOIN_COLUMNS[key] if name in lower), ""
            )
            if found not in columns:
                raise ValueError(
                    f"rank_by: no column for {key!r} in {path.name}; name it as "
                    f"'{key}=<column>'. Columns: {listing}"
                )
            join.append((key, found))
        if not join:
            raise ValueError(f"rank_by needs 'join'; {RANK_BY_TEXT}")
        values: dict[tuple[str, ...], float] = {}
        for record in cast("list[dict[str, object]]", table.to_dict("records")):
            number = _number(record.get(column))
            if number is None:
                continue
            keys = tuple(_join_value(key, record.get(name)) for key, name in join)
            if keys in values and values[keys] != number:
                where = ", ".join(f"{k} {v}" for (k, _), v in zip(join, keys, strict=True))
                raise ValueError(
                    f"rank_by: {path.name} has several {column} values for {where}; add a "
                    "join key (e.g. run or file)"
                )
            values[keys] = number
        return cls(path, column, cast("Literal['max', 'min']", order), join, values)

    def value(self, row: Mapping[str, object]) -> float | None:
        """The table's value for one candidate, or None when no table row matches."""
        own: dict[str, object] = {
            "subject": row.get("subject_id", ""),
            "session": row.get("session_id", ""),
            "run": bids_entities(row).get("run", ""),
            "file": row.get("path", ""),
        }
        return self.values.get(tuple(_join_value(key, own[key]) for key, _ in self.join))

    def describe(self) -> str:
        """``max cnr from T1w.csv (by subject, session, run)``."""
        keys = ", ".join(key for key, _ in self.join)
        return f"{self.order} {self.column} from {self.path.name} (by {keys})"

    def to_dict(self) -> dict[str, Any]:
        """As recorded in the review."""
        return {
            "table": str(self.path.resolve()),
            "column": self.column,
            "order": self.order,
            "join": [f"{key}={name}" for key, name in self.join],
        }

    def best(self, candidates: list[_Candidate]) -> tuple[list[_Candidate], str]:
        """Keep the candidate(s) with the best value; one without a value loses."""
        values = {id(c): self.value(c.row) for c in candidates}
        for candidate in candidates:
            candidate.facts["rank_value"] = values[id(candidate)]
        known = [v for v in values.values() if v is not None]
        if not known:
            return candidates, ""
        best = max(known) if self.order == "max" else min(known)
        kept = [c for c in candidates if values[id(c)] == best]
        dropped = ", ".join(
            f"{series_name(c.facts)} {_fmt(values[id(c)])}" for c in candidates if c not in kept
        )
        return _narrow(
            "rank_by",
            candidates,
            kept,
            f"{self.column} {best:g}, the {self.order} in {self.path.name}",
            f"{self.column} {dropped}",
        )


def is_preference(name: str) -> bool:
    """Whether *name* is a quality preference (``most_slices``, ``run:1`` ...)."""
    return name in PREFERENCES or _RUN_PREFERENCE.match(name) is not None


def validate_rule_order(prefer: Sequence[str] | None) -> list[str]:
    """The quality preferences to apply, in the given order (validated).

    The automatic and stopping rules always run; naming them here is allowed and
    changes nothing. Preferences decide only with the user's words
    (:func:`build_review`); without them they only order the suggestion.

    Raises:
        ValueError: On an unknown or repeated name; the preferences are listed.
    """
    order = [str(name).strip() for name in prefer or []]
    order = [name.replace(" ", "") if name.startswith("run") else name for name in order]
    unknown = [name for name in order if name not in RULES and not is_preference(name)]
    if unknown:
        raise ValueError(
            f"unknown rule(s) {unknown}. Preferences that prefer=[...] can apply, in any "
            f"order: {PREFERENCES}"
        )
    repeated = sorted({name for name in order if order.count(name) > 1})
    if repeated:
        raise ValueError(f"rule(s) listed twice: {repeated}")
    runs = [name for name in order if _RUN_PREFERENCE.match(name)]
    if len(runs) > 1:
        raise ValueError(f"name one run, not {runs}")
    if any(int(name.partition(":")[2]) < 1 for name in runs):
        raise ValueError("runs are counted from 1: 'take run-01' is run:1")
    return [name for name in order if is_preference(name)]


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
        filtered_out: For a ``missing`` row: the series of this session that
            would fill the role but that a selection filter removed, each with
            the filter (``"#7 'T2 COR MPR' (derived/reformatted, coronal, 2D),
            removed by exclude_derived"``).
        suggested: For a ``needs_decision`` row: the candidate the quality
            preferences (:data:`SUGGESTION_ORDER`) would take. Never applied
            without the person: an override ``series: "suggested"`` takes it.
        suggestion: Why that candidate is suggested, in words.
        same_visit: Other sessions of the subject that may be the same visit
            (same date, or no date), each with its candidates for this role.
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
    filtered_out: list[str] = field(default_factory=lambda: [])
    suggested: dict[str, Any] | None = None
    suggestion: str = ""
    same_visit: list[str] = field(default_factory=lambda: [])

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
            "filtered_out": self.filtered_out,
            "suggested": self.suggested,
            "suggestion": self.suggestion,
            "same_visit": self.same_visit,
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
            filtered_out=[str(v) for v in cast("list[str]", data.get("filtered_out", []))],
            suggested=cast("dict[str, Any] | None", data.get("suggested")),
            suggestion=str(data.get("suggestion", "") or ""),
            same_visit=[str(v) for v in cast("list[str]", data.get("same_visit") or [])],
        )


@dataclass
class SetAside:
    """A subject-session of the scope that gets no review rows, and why.

    Attributes:
        unit: ``(collection, subject_id, session_id)``.
        kind: ``no_cross_sectional`` (radiographs or other non-cross-sectional
            objects only) or ``repository_copy`` (every image series is also
            stored in another session).
        reason: In words.
        copy_of: For a copy, the sessions holding the originals.
    """

    unit: Unit
    kind: Literal["no_cross_sectional", "repository_copy"]
    reason: str
    copy_of: list[Unit] = field(default_factory=lambda: [])

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form, as stored in the review record."""
        return {
            "collection": self.unit[0],
            "subject_id": self.unit[1],
            "session_id": self.unit[2],
            "kind": self.kind,
            "reason": self.reason,
            "copy_of": [list(unit) for unit in self.copy_of],
        }


@dataclass
class Review:
    """The review table and how it was made."""

    roles: list[ReviewRole]
    rule_order: list[str]
    rows: list[ReviewRow]
    criteria_planes: list[str]
    set_aside: list[SetAside] = field(default_factory=lambda: [])
    #: The quality preferences the caller passed; empty: none.
    prefer: list[str] = field(default_factory=lambda: [])
    #: The ``rank_by`` table the caller passed, as recorded; None: none.
    rank_by: dict[str, Any] | None = None
    #: The user's words for ``prefer`` / ``rank_by``; empty: they only ordered
    #: the suggestions and decided nothing.
    user_words: str = ""

    @property
    def rules_decide(self) -> bool:
        """Whether ``prefer`` / ``rank_by`` decided rows (only with the user's words)."""
        return bool(self.user_words) and bool(self.prefer or self.rank_by)

    def counts_set_aside(self) -> dict[str, int]:
        """Set-aside subject-sessions per kind."""
        return {
            kind: sum(item.kind == kind for item in self.set_aside)
            for kind in ("no_cross_sectional", "repository_copy")
        }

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
    return unit_of(row)


def _unit_key(unit: Unit) -> list[list[int | str]]:
    return [natural_key(part) for part in unit]


def _unit_text(unit: Unit) -> str:
    return " ".join(part for part in (unit[1], unit[2]) if part) + (
        f" ({unit[0]})" if unit[0] not in ("", ".") else ""
    )


def _set_aside(
    units: Mapping[Unit, list[int]],
    records: Sequence[Mapping[str, object]],
    roles: Sequence[ReviewRole],
    index_frame: pd.DataFrame | None,
    frame: pd.DataFrame,
) -> list[SetAside]:
    """Sessions that are not sessions of their own for these roles (no rows for them).

    A session without any cross-sectional series is not "missing" an MR or CT role
    (unless a role asks for radiographs); a session whose every image series is a
    copy of series in other sessions (``Ref/`` conversions next to ``In/`` DICOM,
    one study exported twice) counts once, under the original. Sessions where the
    selection found a series for a role are never set aside as radiograph-only.
    """
    source = index_frame if index_frame is not None else frame
    in_scope = [
        record
        for record in cast("list[dict[str, object]]", source.to_dict("records"))
        if _unit_of(record) in units
    ]
    scoped = pd.DataFrame(in_scope, columns=source.columns)
    out: list[SetAside] = []
    if not any(PROJECTION_SEQUENCE in role.sequences for role in roles):
        modalities: dict[Unit, set[str]] = {}
        for record in [*in_scope, *records]:
            modalities.setdefault(_unit_of(record), set()).add(str(record.get("modality", "")))
        for unit in sorted(no_cross_sectional_units(scoped), key=_unit_key):
            found = ", ".join(sorted(modalities.get(unit, set()) - {""})) or "non-image objects"
            out.append(
                SetAside(
                    unit,
                    "no_cross_sectional",
                    f"no cross-sectional imaging in this session (only {found}): not a "
                    f"missing {', '.join(role.label for role in roles)}",
                )
            )
    taken = {item.unit for item in out}
    for unit, originals in sorted(repository_copies(scoped).items(), key=lambda i: _unit_key(i[0])):
        if unit in taken or unit not in units:
            continue
        out.append(
            SetAside(
                unit,
                "repository_copy",
                "every image series of this session is also stored under "
                + "; ".join(_unit_text(u) for u in originals[:_MAX_LABELLED])
                + (
                    f" and {len(originals) - _MAX_LABELLED} more"
                    if len(originals) > _MAX_LABELLED
                    else ""
                )
                + " (same series number, description, geometry and acquisition time, or the "
                "same SeriesInstanceUID): a repository copy, counted once there",
                originals,
            )
        )
    return out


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
    entities = [bids_entities(c.row) for c in tied]
    named = sorted(
        {
            key
            for key in {k for e in entities for k in e} - {"sub", "ses"}
            if len({e.get(key, "") for e in entities}) > 1
        }
    )
    if named and named != ["run"]:
        values = sorted({f"{key}-{e[key]}" for e in entities for key in named if key in e})
        return (
            f"tie: {names} differ in their file names ({', '.join(values)}): different images, "
            "not copies of one series"
        )
    repeat_only = set(differing) <= {"series number", "acquisition time"}
    if named == ["run"] and repeat_only:
        runs = sorted({f"run-{e['run']}" for e in entities if "run" in e})
        return f"tie: repeat acquisition ({', '.join(runs)}): {names}"
    if differing and repeat_only:
        times = sorted(
            {str(c.facts["acquisition_time"]) for c in tied if c.facts["acquisition_time"]}
        )
        when = f"acquired {', '.join(times)}" if len(times) > 1 else "other series numbers"
        return f"tie: repeat acquisition ({when}): {names}"
    if not differing:
        times = {str(c.facts["acquisition_time"]) for c in tied}
        same_place = all(_same_place(tied[0].row, c.row) for c in tied[1:])
        if "" not in times and same_place:
            return (
                f"tie: {names} have the same acquisition time and geometry: an identical copy "
                "(the same series stored twice)"
            )
        return (
            f"tie: {names} match on every header fact ({', '.join(keys.values())}) but there "
            "is no acquisition time to tell a repeat acquisition from a stored copy"
        )
    if differing == ["contrast"]:
        states = " vs ".join(sorted({str(c.facts["contrast"]) for c in tied}))
        return f"tie: {names} differ only in contrast certainty ({states})"
    return (
        f"tie: {names} still differ in {', '.join(differing)}, which no rule in the order decides"
    )


def _filtered_out(
    index_frame: pd.DataFrame | None,
    roles: Sequence[ReviewRole],
    manifest: pd.DataFrame,
    criteria: Mapping[str, Any] | None,
) -> dict[tuple[Unit, str], list[str]]:
    """Series that would fill a role but that a selection filter removed, with the filter.

    A session the selection left without a T2 because ``exclude_derived`` removed
    its only T2 (a reformat) is not a session without a T2: its missing row says
    which series was removed and by which filter, so the user can decide.
    """
    if index_frame is None or index_frame.empty or not criteria:
        return {}
    try:
        removed = removal_reasons(index_frame, criteria)
    except ValueError:
        return {}
    if not removed:
        return {}
    in_manifest = set(manifest["path"].astype(str)) if "path" in manifest else set()
    found: dict[tuple[Unit, str], list[str]] = {}
    for role in roles:
        hits = cast("pd.DataFrame", index_frame[_candidate_mask(index_frame, role)])
        records = cast("list[dict[str, object]]", hits.to_dict("records"))
        for label, record in zip(hits.index, records, strict=True):
            key = removed.get(label)
            if key is None or str(record.get("path", "")) in in_manifest:
                continue
            facts = series_facts(record, -1)
            what = ", ".join(
                part
                for part in (
                    "derived/reformatted" if facts["derived"] else "",
                    "localizer" if facts["localizer"] else "",
                    str(facts["plane"] or "plane ?"),
                    str(facts["dimension"]),
                )
                if part
            )
            found.setdefault((_unit_of(record), role.label), []).append(
                f"{series_name(facts)} ({what}), removed by {FILTER_NAMES.get(key, key)}"
            )
    return found


def _index_other_planes(
    index_frame: pd.DataFrame | None, roles: Sequence[ReviewRole], manifest: pd.DataFrame
) -> dict[tuple[Unit, str], list[str]]:
    """Series of the index in another plane than a role asks for, left out of the manifest."""
    if index_frame is None or index_frame.empty:
        return {}
    in_manifest = set(manifest["path"].astype(str)) if "path" in manifest else set()
    found: dict[tuple[Unit, str], list[str]] = {}
    for role in roles:
        if not role.plane:
            continue
        mask = _candidate_mask(index_frame, replace(role, plane="")) & (
            index_frame["plane"].astype(str) != role.plane
        )
        hits = cast("pd.DataFrame", index_frame[mask])
        for record in cast("list[dict[str, object]]", hits.to_dict("records")):
            if str(record.get("path", "")) in in_manifest or _flag(record.get("is_localizer")):
                continue
            facts = series_facts(record, -1)
            found.setdefault((_unit_of(record), role.label), []).append(
                f"{series_name(facts)} ({facts['dimension']} {facts['plane'] or 'plane ?'}, "
                f"{_fmt(facts['slice_thickness_mm'], ' mm')})"
            )
    return found


def _reslice_row(
    unit: Unit,
    session_index: int | None,
    role: ReviewRole,
    others: list[_Candidate],
    index_only: list[str],
) -> ReviewRow | None:
    """A role with a plane that only another plane fills: offer a 3D series for reslicing.

    A ``T2@axial`` session whose only T2 is a 3D sagittal SPACE is not missing a
    T2: the volume can be resliced to axial. The row needs the person's
    decision (pick it, reslice before the roll-out, or exclude). 2D series in
    another plane and series the selection left out are named in the reason of
    the missing row instead.
    """
    usable = [
        c for c in others if not c.facts["localizer"] and c.facts["object_kind"] in {"", "image"}
    ]
    resliceable = [c for c in usable if c.facts["dimension"] == "3D"]
    if resliceable:
        facts = [c.facts for c in usable]
        derived = all(c.facts["derived"] for c in resliceable)
        planes = ", ".join(sorted({str(c.facts["plane"]) or "?" for c in resliceable}))
        return ReviewRow(
            unit,
            session_index,
            role.label,
            "needs_decision",
            None,
            f"needs reslice: no {role.plane} {role.sequence} series in this session, but a 3D "
            f"{planes} one that can be resliced to {role.plane}: {_names(resliceable)}"
            + (" (derived/processed)" if derived else "")
            + "; pick it (and reslice before the roll-out) or exclude this session",
            [{"rule": "requested_plane", "effect": f"needs reslice to {role.plane}"}],
            facts,
            [c.facts["manifest_row"] for c in resliceable],
            derived,
        )
    if not usable and not index_only:
        return None
    named = [f"{describe_series(c.facts)}" for c in usable[:_MAX_LABELLED]]
    hint = (
        f"only 2D series in another plane, too coarse to reslice: {'; '.join(named)}"
        if named
        else ""
    )
    if index_only:
        left_out = ", ".join(index_only[:_MAX_LABELLED])
        hint = (hint + "; " if hint else "") + (
            f"the index has {left_out} in this session, left out by the selection criteria "
            "(e.g. a plane filter); select without the plane to offer a 3D one for reslicing"
        )
    return ReviewRow(
        unit,
        session_index,
        role.label,
        "missing",
        None,
        f"no {role.label} series in this session: {hint}",
    )


def build_review(
    frame: pd.DataFrame,
    roles: Sequence[str | Sequence[str]],
    *,
    prefer: Sequence[str] | None = None,
    criteria: Mapping[str, Any] | None = None,
    scope: Mapping[Unit, int | None] | None = None,
    index_frame: pd.DataFrame | None = None,
    pixel_hints: Mapping[Unit, list[tuple[str, str]]] | None = None,
    check_same_visit: bool = True,
    rank_by: Mapping[str, Any] | None = None,
    user_words: str = "",
) -> Review:
    """Describe the candidates per subject x session x role; pick only what loses nothing.

    Args:
        frame: The ``select_series`` manifest, read with
            :func:`~medmcp_cohort.engine.dataset_query.load_index`.
        roles: The roll-out's inputs, e.g. ``["T1", "T1+contrast", "FLAIR"]``.
        prefer: Quality preferences (:data:`PREFERENCES`, ``run:<n>``). With
            *user_words* they decide, in this order, among candidates the
            automatic rules leave; without, they only order the suggestion and
            such rows stay ``needs_decision``.
        rank_by: A value of an external table to rank candidates by
            (:class:`RankTable`, :data:`RANK_BY_TEXT`); applied before *prefer*,
            and like it decides only with *user_words*.
        user_words: The user's own words asking for *prefer* / *rank_by*
            ("take run-01", "the highest CNR from the MRIQC table"); recorded.
        criteria: The selection criteria as applied (for ``requested_plane``).
        scope: Every subject-session the selection looked at, with its session
            index; those without a selected series get ``missing`` rows. None
            reviews the subject-sessions of the manifest only.
        index_frame: The whole series index, to name series in another plane
            that the selection's criteria left out (for a missing ``@plane`` role).
        pixel_hints: Per subject-session, ``(sequence, text)`` of the
            ``pixel_second_opinion`` hints; a missing row names a hint for its
            role's sequence (as a hint: the row stays missing).
        check_same_visit: Flag sessions of one subject that may be one visit
            (same date, or DICOM studies without a date). False once the person
            said they are separate visits.

    Returns:
        The :class:`Review`, one row per subject-session and role.
    """
    parsed = parse_roles(roles)
    order = validate_rule_order(prefer)
    rank = RankTable.load(rank_by) if rank_by else None
    words = check_user_words(user_words) if str(user_words or "").strip() else ""
    user_rules = (["rank_by"] if rank is not None else []) + order
    decide = bool(words) and bool(user_rules)
    planes = [str(p) for p in cast("list[object]", (criteria or {}).get("plane") or [])]
    frame = frame.reset_index(drop=True)
    records = cast("list[dict[str, object]]", frame.to_dict("records"))
    units: dict[Unit, list[int]] = {}
    for position, record in enumerate(records):
        units.setdefault(_unit_of(record), []).append(position)
    for unit in scope or {}:
        units.setdefault(unit, [])
    set_aside = _set_aside(units, records, parsed, index_frame, frame)
    for item in set_aside:
        units.pop(item.unit, None)
    masks = {role.label: _candidate_mask(frame, role) for role in parsed}
    # For a role with a plane: the same sequence in another plane (3D ones can be resliced).
    other_planes = {
        role.label: _candidate_mask(frame, replace(role, plane="")) & ~masks[role.label]
        for role in parsed
        if role.plane
    }
    index_others = _index_other_planes(index_frame, parsed, frame)
    filtered = _filtered_out(index_frame, parsed, frame, criteria)
    # Roles that name their contrast are decided first, so a series already taken
    # by "T1+contrast" is no longer offered to the complementary "T1-contrast".
    evaluation = sorted(parsed, key=lambda role: bool(role.note))
    coverage = {
        role.label: _CoverageReference.build(
            {
                unit: [records[p] for p in units[unit] if bool(masks[role.label].iloc[p])]
                for unit in units
            },
            criteria,
        )
        for role in parsed
    }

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
            for candidate in candidates:
                flag = coverage[role.label].flag(unit, candidate.row)
                if flag:
                    candidate.facts["coverage_flag"] = flag
            if not candidates and role.label in other_planes:
                row = _reslice_row(
                    unit,
                    session_index(unit),
                    role,
                    [
                        _Candidate(series_facts(records[p], p), records[p])
                        for p in positions
                        if bool(other_planes[role.label].iloc[p])
                    ],
                    index_others.get((unit, role.label), []),
                )
                if row is not None:
                    out[(unit, role.label)] = decided[role.label] = row
                    continue
            if not candidates:
                present = sorted(
                    {
                        str(records[p].get("sequence", ""))
                        + _CONTRAST_MARK.get(str(records[p].get("contrast", "")), "")
                        for p in positions
                    }
                )
                hinted = [
                    text
                    for sequence, text in (pixel_hints or {}).get(unit, [])
                    if sequence in role.sequences
                ]
                removed_here = filtered.get((unit, role.label), [])
                reason = (
                    f"no {role.label} series left: only {'; '.join(removed_here[:_MAX_LABELLED])}"
                    " — include it (select again without that filter) or leave the session out?"
                    if removed_here
                    else f"no {role.label} series in this session (selected here: "
                    f"{', '.join(present) or 'nothing'})"
                )
                row = ReviewRow(
                    unit,
                    session_index(unit),
                    role.label,
                    "missing",
                    None,
                    reason + "".join(f"; not counted, {text}" for text in hinted),
                    filtered_out=removed_here,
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
            context = _RuleContext(
                planes,
                kernel=role.kernel,
                rank=rank,
                plain_t1=_plain_t1(role),
                role_label=role.label,
            )
            coverage_pool: list[_Candidate] = []
            _relate(candidates)
            for rule in DEFAULT_RULE_ORDER:
                # The exclusion rules run even on a single candidate: a lone
                # localizer is no candidate, a lone reformat is flagged, a lone
                # contrast-enhanced series for a plain T1 role is a question.
                if not remaining or (len(remaining) == 1 and rule not in _SINGLE_CANDIDATE_RULES):
                    continue
                outcome = _apply_rule(rule, remaining, context)
                remaining = outcome.kept
                only_derived = only_derived or outcome.only_derived
                if outcome.sentence:
                    steps.append({"rule": rule, "effect": outcome.sentence})
                if outcome.stop is not None:
                    stopped = outcome.stop
                    break
            suggested: _Candidate | None = None
            suggestion = ""
            if stopped is None and len(remaining) > 1:
                if decide:
                    # The user's own rule decides, in their order (their words are recorded).
                    for rule in user_rules:
                        if len(remaining) < 2:
                            break
                        if rule == "full_coverage":
                            coverage_pool = list(remaining)
                        outcome = _apply_rule(rule, remaining, context)
                        remaining = outcome.kept
                        if outcome.sentence:
                            steps.append({"rule": rule, "effect": f"user rule {outcome.sentence}"})
                else:
                    # Without the user's words a prefer / rank_by only orders the suggestion.
                    suggested, suggestion = _suggest(remaining, context, first=user_rules)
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
                    "choose one part, take all parts together (one set for this role), or exclude"
                    if stopped == "multiple_stations"
                    else "choose one series (or exclude)"
                )
            elif len(remaining) > 1:
                status = "needs_decision"
                tied = [c.facts["manifest_row"] for c in remaining]
                reason_end = _tie_reason(remaining) + (
                    "; the user's rule did not decide"
                    if decide
                    else "; alternatives of one part of the body, which the review does not "
                    "choose between by itself"
                )
                if suggested is not None:
                    reason_end += f"; suggestion: {series_name(suggested.facts)} ({suggestion})"
                if user_rules and not decide:
                    reason_end += (
                        f"; {_rules_text(order, rank)} only ordered the suggestion (no user "
                        "words given): the user decides"
                    )
            else:
                pick = remaining[0]
                copies = len(pick.facts.get("copies", []))
                by_user = decide and any(s["rule"] in user_rules for s in steps)
                reason_end = (
                    f"only candidate: {series_name(pick.facts)}"
                    if len(candidates) - copies == 1
                    else f"chosen: {series_name(pick.facts)}"
                    + (
                        f" by the user's rule {words!r} ({_rules_text(order, rank)})"
                        if by_user
                        else ""
                    )
                )
                status, chosen = ("only_derived" if only_derived else "ok"), pick.facts
                extents = [c.facts["coverage_mm"] for c in candidates if c.facts["coverage_mm"]]
                own = pick.facts["coverage_mm"]
                pooled = [c.facts["coverage_mm"] for c in coverage_pool if c.facts["coverage_mm"]]
                borderline = bool(own and pooled and own < FULL_COVERAGE_SHARE * max(pooled))
                if borderline:
                    widest = [c for c in coverage_pool if c.facts["coverage_mm"] == max(pooled)]
                    reason_end += (
                        f"; partial coverage? it covers {own:.0f} mm, only "
                        f"{own / max(pooled):.0%} of the {max(pooled):.0f} mm of "
                        f"{_names(widest)} (a needle-check, add-on or targeted series?)"
                    )
                elif own and extents and own < PARTIAL_WARNING_SHARE * max(extents):
                    reason_end += (
                        f"; partial coverage? it covers {own:.0f} mm, "
                        f"{own / max(extents):.0%} of the largest candidate's {max(extents):.0f} mm"
                    )
                if borderline:
                    status, chosen = "needs_decision", None
                    tied = [c.facts["manifest_row"] for c in coverage_pool]
                    reason_end += "; choose the series that covers what the pipeline needs"
                elif pick.facts.get("coverage_flag"):
                    status, chosen = "needs_decision", None
                    tied = [pick.facts["manifest_row"]]
                    reason_end += (
                        f"; coverage? {pick.facts['coverage_flag']}: use it, or mark this "
                        "session missing?"
                    )
                elif pick.facts["label_conflict"]:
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
                        suggested = pick
                        suggestion = f"the only candidate; check that it is {role.label}"
                        reason_end += (
                            f"; but its contrast is unknown, so it cannot be confirmed as "
                            f"{role.label}"
                        )
            if chosen is not None:
                taken[chosen["manifest_row"]] = role.label
            reason = "; ".join([*(s["effect"] for s in steps), reason_end])
            if len(candidates) > 1:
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
                suggested=None if suggested is None else suggested.facts,
                suggestion=suggestion,
            )
            out[(unit, role.label)] = decided[role.label] = row

    def order_key(unit: Unit) -> tuple[Any, ...]:
        index = session_index(unit)
        return (natural_key(unit[0]), natural_key(unit[1]), index or 0, natural_key(unit[2]))

    if check_same_visit:
        _flag_same_visit(out, units, records, parsed)
    rows = [out[(unit, role.label)] for unit in sorted(units, key=order_key) for role in parsed]
    return Review(
        parsed,
        [*DEFAULT_RULE_ORDER, *user_rules],
        rows,
        planes,
        set_aside,
        order,
        rank_by=None if rank is None else rank.to_dict(),
        user_words=words if decide else "",
    )


def _rules_text(order: Sequence[str], rank: RankTable | None) -> str:
    """``prefer=['run:1'], rank_by max cnr from T1w.csv (by subject, session, run)``."""
    parts = [f"prefer={list(order)}" if order else ""]
    parts.append(f"rank_by {rank.describe()}" if rank is not None else "")
    return ", ".join(part for part in parts if part)


def check_user_words(text: str) -> str:
    """The user's words for a rule (``user_words``), verbatim, or ValueError.

    Like :func:`check_user_reply`: a note the model writes about the user
    ("user wants run-01", "assumed") is not the user's words.
    """
    words = str(text or "").strip().strip("\"'“”„«»").strip()
    lowered = words.lower()
    for pattern, why in _NOT_A_REPLY:
        if pattern.search(lowered):
            raise ValueError(
                f"user_words {words!r} are not the user's words ({why}). Pass prefer / rank_by "
                "with user_words only when the user asked for that rule, with their words "
                "verbatim; without user_words they only order the suggestions."
            )
    return words


#: A candidate below this share of the other sessions' typical (median) extent
#: for the role is flagged: lung bases of an abdominal scan offered as a chest CT.
SHORT_EXTENT_SHARE: Final = 0.5
#: Sessions with a known extent needed besides the candidate's own to compare.
_MIN_REFERENCE_SESSIONS: Final = 2


def _region_of(row: Mapping[str, object]) -> tuple[str | None, str]:
    """The body region a series' study is labelled for, and the label it comes from."""
    from medmcp_cohort.engine.dataset_check import stated_region

    for key in ("body_region", "body_part", "study_description"):
        text = str(row.get(key, "") or "").strip()
        region = stated_region({"series_description": text}) if text else None
        if region is not None:
            return region, text
    return None, ""


@dataclass
class _CoverageReference:
    """What the candidates of one role look like across the sessions (region, extent)."""

    region: str | None
    region_source: str
    extents: dict[Unit, float]

    @classmethod
    def build(
        cls, per_unit: Mapping[Unit, list[dict[str, object]]], criteria: Mapping[str, Any] | None
    ) -> _CoverageReference:
        from medmcp_cohort.engine.dataset_check import stated_region

        patterns: list[str] = []
        for key in ("description", "study_description"):
            value = (criteria or {}).get(key)
            if isinstance(value, str):
                patterns.append(value)
            elif isinstance(value, list):
                patterns.extend(str(v) for v in cast("list[object]", value))
        wanted = stated_region({"series_description": " ".join(patterns)}) if patterns else None
        source = "the selection criteria"
        if wanted is None:
            counts: dict[str, int] = {}
            known = 0
            for rows in per_unit.values():
                found = {r for r in (_region_of(row)[0] for row in rows) if r is not None}
                known += bool(found)
                for region in found:
                    counts[region] = counts.get(region, 0) + 1
            top = max(counts.items(), key=lambda item: item[1], default=None)
            if top is not None and known >= 3 and top[1] * 2 > known:
                wanted, source = top[0], f"{top[1]} of {known} sessions' candidates"
        extents: dict[Unit, float] = {}
        for unit, rows in per_unit.items():
            spans = [
                span
                for row in rows
                if not bool(_flag(row.get("is_localizer")))
                and (span := _through_extent(row)) is not None
            ]
            if spans:
                extents[unit] = max(spans)
        return cls(wanted, source, extents)

    def flag(self, unit: Unit, row: Mapping[str, object]) -> str:
        """Why this candidate may not cover what the role is about, or empty."""
        notes: list[str] = []
        region, label = _region_of(row)
        if self.region is not None and region is not None and region != self.region:
            notes.append(
                f"its study is labelled {region} ('{label}'), the role is {self.region} "
                f"(from {self.region_source})"
            )
        own = _through_extent(row)
        others = [span for other, span in self.extents.items() if other != unit]
        if own is not None and len(others) >= _MIN_REFERENCE_SESSIONS:
            typical = float(np.median(others))
            if own < SHORT_EXTENT_SHARE * typical:
                notes.append(
                    f"it covers {own:.0f} mm along the slice normal, {own / typical:.0%} of the "
                    f"{typical:.0f} mm median of the other sessions' candidates for this role"
                )
        return "; ".join(notes)


def _suggest(
    candidates: list[_Candidate], context: _RuleContext, first: Sequence[str] = ()
) -> tuple[_Candidate | None, str]:
    """The candidate the preferences would take, and why; never applied by itself.

    *first* (the caller's ``prefer`` / ``rank_by`` given without the user's
    words) orders before :data:`SUGGESTION_ORDER`; a candidate with a coverage
    flag is suggested only when every candidate has one.
    """
    remaining = list(candidates)
    reasons: list[str] = []
    unflagged = [c for c in remaining if not c.facts.get("coverage_flag")]
    if unflagged and len(unflagged) < len(remaining):
        remaining = unflagged
        reasons.append(
            "not "
            + ", ".join(
                f"{series_name(c.facts)} ({c.facts['coverage_flag']})"
                for c in candidates
                if c not in unflagged
            )
        )
    for rule in first:
        if len(remaining) < 2:
            break
        outcome = _apply_rule(rule, remaining, context)
        remaining = outcome.kept
        if outcome.sentence:
            reasons.append(outcome.sentence)
    extents = {id(c): c.facts["coverage_mm"] for c in remaining}
    if all(extents.values()):
        widest = max(cast("float", v) for v in extents.values())
        full = [c for c in remaining if extents[id(c)] >= FULL_COVERAGE_SHARE * widest]
        short = [c for c in remaining if c not in full]
        if short:
            remaining = full
            reasons.append(
                f"covers at least {FULL_COVERAGE_SHARE:.0%} of the widest {widest:.0f} mm; "
                + ", ".join(
                    f"{series_name(c.facts)} covers {extents[id(c)]:.0f} mm "
                    f"({extents[id(c)] / widest:.0%})"
                    for c in short
                )
            )
    for rule in SUGGESTION_ORDER:
        if len(remaining) < 2:
            break
        outcome = _apply_rule(rule, remaining, context)
        remaining = outcome.kept
        if outcome.sentence:
            reasons.append(outcome.sentence)
    if len(remaining) != 1:
        return None, ""
    return remaining[0], "; ".join(reasons)


def _unit_dates(
    units: Mapping[Unit, list[int]], records: Sequence[Mapping[str, object]]
) -> dict[Unit, str]:
    """Per subject-session: its date, ``undated-study`` (a DICOM study without one), or ""."""
    out: dict[Unit, str] = {}
    for unit, positions in units.items():
        if not positions:
            continue
        first = records[positions[0]]
        date = str(first.get("session_date", "") or "")
        keyed_by_study = (
            str(first.get("input_kind", "")) == "dicom"
            and bool(str(first.get("study_uid", "")))
            and unit[2] == str(first.get("study_uid", ""))
        )
        out[unit] = date or ("undated-study" if keyed_by_study else "")
    return out


def _flag_same_visit(
    out: dict[tuple[Unit, str], ReviewRow],
    units: Mapping[Unit, list[int]],
    records: Sequence[Mapping[str, object]],
    roles: Sequence[ReviewRole],
) -> None:
    """Rows of sessions that may be one visit: compare them, do not count them twice.

    The index groups DICOM series by patient and study date, so studies of one
    date are one session, except when it keeps them apart (their descriptions
    name different timepoints, other scanners) or when there is no date (each
    StudyInstanceUID is then a session of its own). A partial study next to the
    full one of the same day would then never be compared with it. Where two
    or more such sessions of a subject have candidates for a role, each of
    those rows names the others' candidates and becomes ``needs_decision``:
    keep one (exclude the other session) or keep both (separate timepoints).
    A pick becomes the suggestion.
    """
    dates = _unit_dates(units, records)
    groups: dict[tuple[str, str, str], list[Unit]] = {}
    for unit, date in dates.items():
        if date:
            groups.setdefault((unit[0], unit[1], date), []).append(unit)
    for (_, _, date), members in groups.items():
        if len(members) < 2:
            continue
        for role in roles:
            rows = {
                unit: out[(unit, role.label)]
                for unit in members
                if (unit, role.label) in out and out[(unit, role.label)].candidates
            }
            if len(rows) < 2:
                continue
            for unit, row in rows.items():
                others = [
                    f"session {other[2]}: "
                    + "; ".join(describe_series(c) for c in rows[other].candidates[:_MAX_LABELLED])
                    for other in rows
                    if other != unit
                ]
                why = (
                    f"the index kept {len(rows)} studies of this subject on {date} as separate "
                    "sessions"
                    if date != "undated-study"
                    else f"{len(rows)} studies of this subject have no date, so the index keeps "
                    "each as its own session and cannot tell whether they are one visit"
                )
                row.same_visit = others
                note = (
                    f"same_visit?: {why}; the other session(s) also have {role.label} candidates "
                    f"({' | '.join(others)}). One visit split into studies (keep the series of one "
                    "session, exclude the other) or separate timepoints (keep both)?"
                )
                if row.status in {"ok", "only_derived"} and row.chosen is not None:
                    row.suggested = row.chosen
                    row.suggestion = "the pick of this session, if the sessions are separate visits"
                    row.tied = [int(row.chosen["manifest_row"])]
                    row.chosen = None
                    row.status = "needs_decision"
                row.reason = f"{row.reason}; {note}"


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
        suggested = row.suggested or {}
        records.append(
            {
                "draft_status": DRAFT_STATUS,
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
                "suggested_series_number": suggested.get("series_number", ""),
                "suggestion": (
                    f"{series_name(suggested)}: {row.suggestion}" if row.suggested else ""
                ),
                "candidates": " | ".join(describe_series(c) for c in row.candidates),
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
    for suffix in (*DRAFT_SUFFIXES.values(), *LEGACY_REVIEW_SUFFIXES):
        if path.name.endswith(suffix):
            return path.parent, path.name.removesuffix(suffix)
    raise ValueError(
        f"{path} is not a review_selection output: pass the <name>_review_DRAFT.csv it returned"
    )


def review_paths(folder: Path, stem: str) -> dict[str, Path]:
    """The draft review files of *stem*: ``csv``, ``html`` and ``json``."""
    return {kind: folder / f"{stem}{suffix}" for kind, suffix in DRAFT_SUFFIXES.items()}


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
) -> tuple[dict[Unit, int | None] | None, pd.DataFrame | None]:
    """Subject-sessions of the index within the selection's unit-level criteria.

    Returns:
        The scope, and the index rows within it (None without an index).
    """
    if index_path is None or not index_path.is_file():
        return None, None
    from medmcp_cohort.engine.dataset_query import select_from_index

    scoped: dict[str, Any] = {key: criteria[key] for key in _SCOPE_CRITERIA if key in criteria}
    # A session holding only a scout is still a session of the cohort.
    scoped.update(include_localizers=True, include_masks=True)
    frame = select_from_index(load_index(index_path), scoped).selected
    scope: dict[Unit, int | None] = {}
    for record in cast("list[dict[str, object]]", frame.to_dict("records")):
        number = _number(record.get("session_index"))
        scope.setdefault(_unit_of(record), None if number is None else int(number))
    return scope, frame


def _hints_by_unit(
    index_path: Path | None, index_frame: pd.DataFrame | None
) -> dict[Unit, list[tuple[str, str]]]:
    """``pixel_second_opinion`` sequence hints per subject-session, as text."""
    if index_path is None or index_frame is None:
        return {}
    from medmcp_cohort.engine.pixels import PIXEL_HINTS_FILENAME, hint_text

    path = index_path.with_name(PIXEL_HINTS_FILENAME)
    if not path.is_file():
        return {}
    hints = pd.read_csv(path, dtype=str, keep_default_na=False)
    units = {
        str(record.get("path", "")): _unit_of(record)
        for record in cast("list[dict[str, object]]", index_frame.to_dict("records"))
    }
    out: dict[Unit, list[tuple[str, str]]] = {}
    for hint in cast("list[dict[str, object]]", hints.to_dict("records")):
        sequence = str(hint.get("pixel_sequence_hint", "") or "")
        unit = units.get(str(hint.get("path", "")))
        if not sequence or unit is None:
            continue
        name = str(hint.get("series_description", "") or Path(str(hint.get("path", ""))).name)
        out.setdefault(unit, []).append((sequence, f"'{name}': {hint_text(hint)}"))
    return out


@dataclass
class ReviewFiles:
    """Where a review was written."""

    csv: Path
    html: Path
    record: Path
    frame: pd.DataFrame
    #: What happened to an earlier review of the same name, for the user.
    notice: str = ""


def run_review(
    manifest_path: Path,
    roles: Sequence[str | Sequence[str]],
    *,
    prefer: Sequence[str] | None = None,
    output_dir: Path | None = None,
    check_same_visit: bool = True,
    rank_by: Mapping[str, Any] | None = None,
    user_words: str = "",
) -> tuple[Review, ReviewFiles, dict[str, Any]]:
    """Review a ``select_series`` manifest and write the DRAFT CSV, HTML and record.

    Args:
        manifest_path: The ``<name>_series.csv`` of ``select_series``.
        roles: The roll-out's inputs.
        prefer: Quality preferences; they decide, in order, only with
            *user_words*, else they order the suggestions (see
            :func:`build_review`).
        rank_by: A value of an external table to rank by (see :class:`RankTable`).
        user_words: The user's words asking for *prefer* / *rank_by*.
        output_dir: Folder for the files (default: next to the manifest).
        check_same_visit: Flag sessions of one subject that may be one visit.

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
    scope, index_frame = _selection_scope(index_path, criteria)
    review = build_review(
        frame,
        roles,
        prefer=prefer,
        criteria=criteria,
        scope=scope,
        index_frame=index_frame,
        pixel_hints=_hints_by_unit(index_path, index_frame),
        check_same_visit=check_same_visit,
        rank_by=rank_by,
        user_words=user_words,
    )
    index_info = _hashed(index_path)
    if index_at_selection and index_info["sha256"] and index_info["sha256"] != index_at_selection:
        raise ValueError(
            f"the index {index_path} changed since select_series wrote {manifest.name}; "
            "re-run select_series, then review the new manifest"
        )
    out_dir = Path(output_dir) if output_dir is not None else manifest.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    from medmcp_cohort.engine.index_upkeep import REVIEW_SUFFIXES, archive_previous

    # An earlier review of this name, and the confirmation made from it, go to the
    # archive instead of lying next to the new review as if they belonged to it.
    notice = archive_previous(
        out_dir,
        stem,
        REVIEW_SUFFIXES,
        writes=DRAFT_SUFFIXES.values(),
        what=f"review of selection '{stem}'",
        current=f"{stem}{DRAFT_SUFFIXES['csv']} next to this archive folder is the current review",
    )
    table = review_frame(review)
    paths = review_paths(out_dir, stem)
    csv_path = paths["csv"]
    table.to_csv(csv_path, index=False)
    record: dict[str, Any] = {
        "kind": REVIEW_KIND,
        "status": "DRAFT - not confirmed. This review describes the candidates; the final "
        f"selection exists only after confirm_selection writes {stem}_confirmed.csv.",
        "draft": True,
        "confirmed": False,
        "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "rule_version": RULE_VERSION,
        "rule_order": review.rule_order,
        "prefer": review.prefer,
        "rank_by": review.rank_by,
        "user_words": review.user_words,
        "rules_decided": review.rules_decide,
        "check_same_visit": check_same_visit,
        "rules": {name: rule_text(name) for name in review.rule_order},
        "suggestion_order": list(SUGGESTION_ORDER),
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
        "counts_set_aside": review.counts_set_aside(),
        "set_aside": [item.to_dict() for item in review.set_aside],
        "rows": [row.to_dict() for row in review.rows],
    }
    record_path = paths["json"]
    record_path.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    html_path = paths["html"]
    html_path.write_text(render_html(review, record), encoding="utf-8")
    record_written(csv_path, record_path, html_path)
    return review, ReviewFiles(csv_path, html_path, record_path, table, notice), record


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
.draft { background:var(--nd-bg); color:var(--nd-fg); font-weight:700; padding:8px 12px;
  border-radius:8px; margin:0 0 12px; }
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
        suggestion = (
            f"<div class='small'>suggestion: {esc(series_name(row.suggested))} "
            f"({esc(row.suggestion)})</div>"
            if row.suggested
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
            f"<td>{chosen}{suggestion}</td><td class='reason'>{esc(row.reason)}</td>"
            f"<td>{'<ul>' + alternatives + '</ul>' if alternatives else ''}</td></tr>"
        )
    roles = ", ".join(esc(r.label) for r in review.roles)
    notes = "".join(f"<p class='meta'>{esc(r.note)}</p>" for r in review.roles if r.note)
    manifest = cast("Mapping[str, Any]", record.get("manifest", {}))
    rules = " → ".join(esc(name) for name in review.rule_order)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>DRAFT series review (not confirmed)</title><style>{_STYLE}</style></head><body>"
        "<p class='draft'>DRAFT - NOT CONFIRMED. This page describes the candidates; nothing "
        "here is the final selection until confirm_selection has written the confirmed "
        "list.</p>"
        f"<h1>DRAFT series review: {roles}</h1>"
        f"<p class='meta'>Manifest {esc(str(manifest.get('path', '')))} (sha256 "
        f"{esc(str(manifest.get('sha256', ''))[:16])}…), rules v{RULE_VERSION}: {rules}. "
        f"Created {esc(str(record.get('created', '')))}.</p>{notes}"
        f"<div class='counts'>{''.join(buttons)}</div>"
        "<div class='wrap'><table><thead><tr><th>Subject</th><th>Session</th><th>Role</th>"
        "<th>Status</th><th>Chosen</th><th>Why</th><th>Alternatives</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
        + (
            f"<h2>Set aside ({len(review.set_aside)} subject-sessions, no rows)</h2><ul>"
            + "".join(
                f"<li>{esc(_unit_text(item.unit))}: {esc(item.reason)}</li>"
                for item in review.set_aside
            )
            + "</ul>"
            if review.set_aside
            else ""
        )
        + "<p class='meta'>Nothing is rolled out from this page. Confirm with "
        "confirm_selection, giving an override (a series, 'suggested' or 'exclude') for "
        "every needs_decision and multiple_stations row. only_derived rows pass as they "
        "are, flagged.</p>"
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
    #: What happened to an earlier confirmation of the same name, for the user.
    notice: str = ""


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
            "'suggested' | 'all_parts' (multiple_stations: every part as one set) | "
            "'exclude'}:\n" + "\n".join(lines) + more
        )


#: Override ``series`` values that keep every part of a multiple_stations row.
ALL_PARTS: Final = frozenset({"all_parts", "all", "all_parts_together", "all_together"})

#: An acceptance in a reply: it answers every open row with what was shown.
_ACCEPTS: Final = re.compile(
    r"(?<![a-zäöü])(?:ok(?:ay)?|yes|yep|yeah|sure|fine|agreed?|accept\w*|approve\w*|correct|"
    r"perfect|great|go ahead|looks good|sounds good|do it|take (?:them|it|those|these|the)|"
    r"ja|jawohl|jo|passt|gut|einverstanden|genau|korrekt|richtig|perfekt|klar|"
    r"in ordnung|so lassen|nimm (?:sie|die|den|das)|übernimm|mach(?:'s| es| das)?|"
    r"best[äa]tig\w*|confirm\w*)(?![a-zäöü])"
)
#: Words of a reply that state one rule for every row ("per exam the thinnest").
_FOR_ALL: Final = re.compile(
    r"(?<![a-zäöü])(?:all|alle\w*|each|every\w*|per|pro|jede\w*|jeweils|immer|always|both|"
    r"beide\w*|überall|everywhere|generell|in general)(?![a-zäöü])"
)
#: Words that answer "only derived / reformats: use them?".
_DERIVED_WORDS: Final = re.compile(
    r"(?<![a-zäöü])(?:derived|reformat\w*|mpr|abgeleitet\w*|processed|use them|verwende\w*)"
    r"(?![a-zäöü])"
)
#: Words that exclude or mark missing.
_EXCLUDE_WORDS: Final = re.compile(
    r"(?<![a-zäöü])(?:exclude\w*|ausschlie\w*|ausgeschlossen|weglassen|weg|raus|drop\w*|"
    r"leave \w+ out|leave out|missing|fehlend\w*|ohne|without|none|keine?\w*|nicht|not)"
    r"(?![a-zäöü])"
)
#: Words of a reply that take the suggestions.
_SUGGESTION_WORDS: Final = re.compile(r"suggest\w*|vorschl[aä]g\w*|empfehl\w*|recommend\w*")


def _words(text: str) -> list[str]:
    return [word for word in re.split(r"[^0-9a-zäöüß]+", text.lower()) if word]


def _mentions(reply: str, text: str) -> bool:
    """Whether *reply* names a word of *text* (4+ letters sharing a 4-letter start)."""
    own = [w for w in _words(reply) if len(w) >= 4 and not w.isdigit()]
    for word in (w for w in _words(text) if len(w) >= 4 and not w.isdigit()):
        if any(w.startswith(word[:4]) and (word.startswith(w[:4])) for w in own):
            return True
    return False


def reply_answers(
    reply: str,
    row: ReviewRow,
    decision: Mapping[str, Any] | None,
    take_suggestions: bool,
) -> bool:
    """Whether the user's *reply* answers this open row (needs_decision, stations, derived).

    It does when it accepts what was shown ("ok", "ja, passt so"), states a rule
    for every row ("per exam the thinnest"), or names the row: its subject or
    session, the chosen series' number or a word of its description or study
    ("die Serie vor der Biopsie"), the kind of answer (exclude / missing, take
    all parts, the suggestions, derived series). A reply about something else
    ("the conventional reconstruction, please" to "only derived, use them?")
    does not.
    """
    text = reply.lower()
    if _ACCEPTS.search(text) or _FOR_ALL.search(text):
        return True
    subject = row.unit[1].lower()
    tail = re.findall(r"\d{3,}", subject)
    if subject and (subject in text or any(t in _words(text) for t in tail)):
        return True
    if row.unit[2] and row.unit[2].lower() in text:
        return True
    action = "" if decision is None else str(decision.get("action", ""))
    if decision is None:
        if row.status == "only_derived":
            return bool(_DERIVED_WORDS.search(text))
        return take_suggestions and bool(_SUGGESTION_WORDS.search(text))
    if action == "exclude":
        return bool(_EXCLUDE_WORDS.search(text))
    if action == "suggestion":
        return bool(_SUGGESTION_WORDS.search(text))
    if action == "all_parts":
        return bool(
            re.search(
                r"(?<![a-zäöü])(?:together|zusammen|parts|teile|seiten|sides|stationen|stations)",
                text,
            )
        )
    chosen = cast("dict[str, Any]", decision.get("series") or {})
    number = str(chosen.get("series_number", "") or "")
    if number and number in _words(text):
        return True
    if chosen.get("laterality") in {LEFT, RIGHT} and name_side(text)[0] == chosen["laterality"]:
        return True  # "nur die rechte Seite" names the right-side part
    return _mentions(
        text,
        " ".join(
            str(chosen.get(key, "") or "")
            for key in ("description", "study_description", "name_entities")
        ),
    )


class UnansweredRowsError(UnresolvedRowsError):
    """The user's reply does not answer some open rows; the message lists them."""

    def __init__(self, rows: list[ReviewRow], reply: str) -> None:
        """Keep the rows and say that the reply does not answer them."""
        super().__init__(rows)
        lines = []
        for row in rows[:25]:
            where = "/".join(part for part in row.unit if part)
            lines.append(f"- {where} {row.role} ({row.status}): {_short_reason(row.reason)}")
        more = f"\n... and {len(rows) - 25} more" if len(rows) > 25 else ""
        self.args = (
            f"not confirmed: the user's reply {reply!r} does not answer {len(rows)} open "
            "row(s), so they are still open. Ask the user about these rows (with their options) "
            "and confirm with their answer; do not decide them yourself:\n"
            + "\n".join(lines)
            + more,
        )


#: Words that ask for one part only (against all parts together).
_ONE_PART_WORDS: Final = re.compile(
    r"(?<![a-zäöü])(?:one part|only one|single|einzeln\w*|nur eine[nr]?|eine station|einen teil|"
    r"one station|one slab)(?![a-zäöü])"
)
#: Words that ask for every part together.
_TOGETHER_WORDS: Final = re.compile(
    r"(?<![a-zäöü])(?:together|zusammen|all parts|alle teile|alle stationen|all stations|"
    r"both sides|beide seiten)(?![a-zäöü])"
)
#: Words that leave out whatever the rest of the reply does not keep.
_THE_REST: Final = re.compile(
    r"(?<![a-zäöü])(?:rest|others?|übrig\w*|andere[nrsm]?|sonst\w*|everything else)(?![a-zäöü])"
)
#: Words for "one side" without naming it.
_ONE_SIDE: Final = re.compile(
    r"(?<![a-zäöü])(?:one side|one-sided|unilateral\w*|einseitig\w*|eine seite|nur eine seite)"
)


def _sentences(reply: str) -> list[str]:
    return [part for part in re.split(r"[.;!?\n]+", reply.lower()) if part.strip()]


def _names_row(sentence: str, row: ReviewRow, parts: Sequence[Mapping[str, Any]]) -> bool:
    """Whether *sentence* names the row: subject, session, a series of *parts* or its side."""
    words = _words(sentence)
    subject = row.unit[1].lower()
    core = re.sub(r"^(?:sub|subject|patient|pat)[-_ ]?", "", subject)
    digits = re.findall(r"\d{2,}", subject)
    if subject in sentence or (len(core) >= 2 and core in words) or any(d in words for d in digits):
        return True
    if row.unit[2] and row.unit[2].lower() in sentence:
        return True
    for part in parts:
        number = str(part.get("series_number", "") or "")
        if (
            number
            and number in words
            and (len(number) >= 2 or re.search(rf"(?:#|seri\w*|nr\.?)\s*{number}(?!\d)", sentence))
        ):
            return True
    if _mentions(sentence, " ".join(str(p.get("description", "") or "") for p in parts)):
        return True
    side = combined_side(list(parts))
    named, _ = name_side(sentence)
    return (side in {LEFT, RIGHT} and named == side) or (
        side in {LEFT, RIGHT} and bool(_ONE_SIDE.search(sentence))
    )


def _role_doubted(sentence: str, row: ReviewRow) -> bool:
    """'If there is no real T2, mark it missing' for a row whose candidates are doubtful T2."""
    base = row.role.split("+")[0].split("@")[0].strip().lower()
    if not base or base not in _words(sentence):
        return False
    return any(c.get("label_conflict") for c in row.candidates) or bool(
        re.search(rf"\bnot\b[^;]{{0,40}}{re.escape(base)}", row.reason.lower())
    )


def untraced_override(reply: str, row: ReviewRow, decision: Mapping[str, Any]) -> str:
    """Why the user's *reply* does not ask for this override, or empty when it does.

    An override that drops a whole row (``exclude``) or every part but one of a
    ``multiple_stations`` row must come from the reply: a sentence that excludes
    and names the subject, session, series or side (or "the rest"), or, for a
    row whose candidates are doubtful as the role, "no real T2: missing".
    ``all_parts`` is refused when the reply asks for one part only. Word-based,
    like :func:`reply_answers`.
    """
    action = str(decision.get("action", ""))
    sentences = _sentences(reply)
    if action == "exclude" and row.status != "missing":
        for sentence in sentences:
            if not _EXCLUDE_WORDS.search(sentence):
                continue
            if (
                _names_row(sentence, row, row.candidates)
                or _THE_REST.search(sentence)
                or _role_doubted(sentence, row)
            ):
                return ""
        return "the reply does not say to leave out this subject, session, series or side"
    if row.status != "multiple_stations":
        return ""
    if action == "all_parts":
        text = reply.lower()
        if _ONE_PART_WORDS.search(text) and not _TOGETHER_WORDS.search(text):
            return "the reply asks for one part, not all parts together"
        return ""
    if action in {"pick", "suggestion"}:
        chosen = cast("dict[str, Any]", decision.get("series") or {})
        if any(_names_row(sentence, row, [chosen]) for sentence in sentences):
            return ""
        if _TOGETHER_WORDS.search(reply.lower()):
            return "the reply asks for all parts together, not one part"
        return "the reply does not name this part (series or side); the others would be dropped"
    return ""


class UntracedOverridesError(UnresolvedRowsError):
    """Overrides the user's reply does not ask for; their rows stay open."""

    def __init__(self, found: list[tuple[ReviewRow, str, str]], reply: str) -> None:
        """Keep the rows and list each override with why the reply does not carry it."""
        super().__init__([row for row, _, _ in found])
        lines = [
            f"- {'/'.join(p for p in row.unit if p)} {row.role}: override {series!r} — {why}"
            for row, series, why in found[:25]
        ]
        more = f"\n... and {len(found) - 25} more" if len(found) > 25 else ""
        self.args = (
            f"not confirmed: the user's reply {reply!r} does not ask for {len(found)} "
            "override(s), so these rows are still open. Ask the user about them (with their "
            "options and facts, such as the side each part lies on) and confirm with their "
            "answer; never exclude or drop parts yourself:\n" + "\n".join(lines) + more,
        )


def _short_reason(text: str, limit: int = 200) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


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
    record_path = review_paths(folder, stem)["json"]
    legacy = folder / f"{stem}_review.json"
    if not record_path.is_file() and legacy.is_file():
        raise ValueError(
            f"{legacy.name} was written by an earlier review_selection that picked series by "
            "quality rules without asking; it cannot be confirmed. Run review_selection again "
            "and show the new draft to the user."
        )
    if not record_path.is_file():
        raise FileNotFoundError(f"{record_path} not found; re-run review_selection")
    record = cast("dict[str, Any]", json.loads(record_path.read_text(encoding="utf-8")))
    if record.get("kind") != REVIEW_KIND:
        raise ValueError(f"{record_path} is not a review_selection record")
    return folder, stem, record


#: A confirmation sooner than this after the review cannot carry a reply to it.
MIN_REVIEW_AGE_S: Final = 20.0
#: Notes a model writes about a confirmation instead of quoting the person.
_NOT_A_REPLY: Final = (
    (
        re.compile(
            r"\b(?:the )?(?:user|doctor|clinician|physician|radiologist|requester|person)s?\b"
            r".{0,40}\b(?:approv|confirm|agree|accept|ok(?:ay)?\b|said|wants?|asked)"
        ),
        "it describes the user instead of quoting them",
    ),
    (
        re.compile(
            r"\b(?:approv|confirm|accept)\w*\b.{0,20}\b(?:by|from) (?:the )?"
            r"(?:user|doctor|clinician|physician|radiologist|requester|person)\b"
        ),
        "it describes the user instead of quoting them",
    ),
    (
        re.compile(r"\bauto(?:matic(?:ally)?|[- ]?confirm\w*)\b|\bimplicit(?:ly)?\b|\bassumed\b"),
        "it says the confirmation was automatic or assumed",
    ),
    (
        re.compile(r"\bno (?:objection|reply|response|answer|correction)s?\b"),
        "silence is not a confirmation",
    ),
    (
        re.compile(
            r"\bvia (?:chat|e-?mail|message|phone)\b"
            r"|\b(?:confirm|approv|agree|accept)\w*\b.{0,40}\bon \d{4}-\d{2}-\d{2}\b"
        ),
        "it records a channel or date instead of the reply",
    ),
    (
        re.compile(r"^\s*(?:n/?a|none|-+|\.+|tbd|todo|placeholder|<[^>]*>)\s*$"),
        "it is a placeholder",
    ),
)


def check_user_reply(user_reply: str, record: Mapping[str, Any]) -> str:
    """The person's reply to the review, verbatim, or ValueError.

    ``confirm_selection`` turns a review into the manifest a pipeline runs on,
    so it needs the person's own words in reply to the table they were shown.
    Notes a model writes about the confirmation ("User approved selection as
    is", "Automatic confirmation", "Confirmed by user via chat on 2025-09-29")
    are refused, as is text copied from the review itself.

    Args:
        user_reply: What the person wrote, verbatim (quotes are stripped).
        record: The review record (its summary and reasons are not a reply).

    Returns:
        The reply as it will be recorded.

    Raises:
        ValueError: Saying why the text is not a reply and what to do instead.
    """
    reply = str(user_reply or "").strip().strip("\"'\u201c\u201d\u201e\u00ab\u00bb").strip()
    advice = (
        " Show the review table to the user, wait for their answer in a later turn, then "
        "call confirm_selection with user_reply set to their words, verbatim (e.g. 'yes, "
        "take them' or 'ok but exclude P07'). Never write a confirmation yourself."
    )
    if not reply or not any(ch.isalnum() for ch in reply):
        raise ValueError("not confirmed: user_reply is empty." + advice)
    lowered = reply.lower()
    for pattern, why in _NOT_A_REPLY:
        if pattern.search(lowered):
            raise ValueError(
                f"not confirmed: user_reply {reply!r} is not the user's reply ({why})." + advice
            )
    copied = " ".join(
        [str(row.get("reason", "")) for row in cast("list[dict[str, Any]]", record.get("rows", []))]
    ).lower()
    if len(lowered) >= 24 and lowered in copied:
        raise ValueError(
            f"not confirmed: user_reply {reply!r} is copied from the review, not the user's "
            "reply." + advice
        )
    return reply


def check_review_age(record: Mapping[str, Any], *, min_age_s: float | None = None) -> None:
    """Refuse a confirmation issued right after the review, in the same turn.

    Args:
        record: The review record.
        min_age_s: Minimum age of the review (default :data:`MIN_REVIEW_AGE_S`).

    Raises:
        ValueError: When the review was written less than *min_age_s* ago.
    """
    created = str(record.get("created") or "")
    try:
        written = datetime.fromisoformat(created)
    except ValueError:
        return
    age = (datetime.now(tz=UTC) - written).total_seconds()
    if 0 <= age < (MIN_REVIEW_AGE_S if min_age_s is None else min_age_s):
        raise ValueError(
            f"not confirmed: review_selection wrote this table {age:.0f} s ago, so the user "
            "cannot have seen and answered it. Never call confirm_selection in the same turn "
            "as review_selection: show the picks (review_table_markdown, the rows to decide) "
            "and stop; confirm after the user replies, with user_reply set to their words."
        )


def review_record(review_path: Path) -> dict[str, Any]:
    """The JSON record of a review, given any of its files."""
    return _review_record(Path(review_path))[2]


def confirm_review(
    review_path: Path,
    overrides: Sequence[Mapping[str, object]] = (),
    *,
    note: str = "",
    user_reply: str = "",
    take_suggestions: bool = False,
) -> Confirmation:
    """Apply overrides, refuse while a decision is open, write the confirmed manifest.

    Every call starts from the review as written: pass all overrides each time.

    Args:
        review_path: The ``<name>_review_DRAFT.csv`` (or ``.json`` / ``.html``).
        overrides: ``{subject_id, session_id?, role, series}``; ``series`` is a
            path, series number or series UID of the session, ``"suggested"``
            (the row's suggestion) or ``"exclude"``.
            Without ``session_id`` the override must match one session, except
            ``exclude``, which then covers every session of the subject.
        take_suggestions: Every open row without an override takes its
            suggestion (only when the person said so); rows without one stay open.
        note: Free text recorded with the confirmation (who, why).
        user_reply: The person's reply to the review, verbatim (recorded; the
            tool checks it with :func:`check_user_reply` first).

    Returns:
        The :class:`Confirmation`.

    Raises:
        UnresolvedRowsError: A ``needs_decision`` or ``multiple_stations`` row has
            no override.
        ValueError: An override names no row or no series of its session, two
            roles of a session got one series, or the review or manifest changed.
    """
    folder, stem, record = _review_record(Path(review_path))
    csv_path = review_paths(folder, stem)["csv"]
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
        suggested = override.series.lower() == "suggested"
        all_parts = override.series.lower().replace(" ", "_") in ALL_PARTS
        if all_parts:
            open_rows = [i for i in targets if rows[i].status == "multiple_stations"]
            if len(open_rows) != 1:
                raise ValueError(
                    f"override 'all_parts' for {override.subject_id} {override.session_id} "
                    f"{role.label} matches {len(open_rows)} multiple_stations rows; 'all_parts' "
                    "keeps every part of a multiple_stations row (add session_id if the subject "
                    "has several)"
                )
            targets = open_rows
            exclude = suggested = False
        if suggested:
            open_rows = [i for i in targets if rows[i].suggested is not None]
            if len(open_rows) != 1:
                raise ValueError(
                    f"override 'suggested' for {override.subject_id} {override.session_id} "
                    f"{role.label} matches {len(open_rows)} review rows with a suggestion; "
                    "add session_id, or name the series"
                )
            targets = open_rows
        if not exclude and not suggested and not all_parts and len(targets) > 1:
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
                decisions[i] = {"action": "exclude", "given": override.series}
                entry["action"] = "exclude"
            elif all_parts:
                parts = [c for c in row.candidates if int(c["manifest_row"]) in set(row.tied)]
                decisions[i] = {"action": "all_parts", "series": parts[0], "parts": parts}
                entry["action"] = "all_parts"
                entry["chosen"] = [
                    {k: p[k] for k in ("path", "series_uid", "series_number", "description")}
                    for p in parts
                ]
            elif suggested:
                pick = cast("dict[str, Any]", row.suggested)
                decisions[i] = {"action": "suggestion", "series": pick}
                entry["action"] = "suggestion"
                entry["chosen"] = {
                    k: pick[k] for k in ("path", "series_uid", "series_number", "description")
                }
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
                decisions[i] = {"action": "pick", "series": pick, "given": override.series}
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

    if take_suggestions:
        for i, row in enumerate(rows):
            if row.status in UNRESOLVED and i not in decisions and row.suggested is not None:
                decisions[i] = {"action": "suggestion", "series": row.suggested}
                applied.append(
                    {
                        "collection": row.unit[0],
                        "subject_id": row.unit[1],
                        "session_id": row.unit[2],
                        "role": row.role,
                        "series": "suggested",
                        "status_at_review": row.status,
                        "applied_at": now,
                        "action": "suggestion",
                        "chosen": {
                            k: row.suggested[k]
                            for k in ("path", "series_uid", "series_number", "description")
                        },
                        "reason": row.suggestion,
                    }
                )
    unresolved = [
        row for i, row in enumerate(rows) if row.status in UNRESOLVED and i not in decisions
    ]
    if unresolved:
        raise UnresolvedRowsError(unresolved)
    if user_reply.strip():
        unanswered = [
            row
            for i, row in enumerate(rows)
            if (row.status in UNRESOLVED or (row.status == "only_derived" and i not in decisions))
            and not reply_answers(user_reply, row, decisions.get(i), take_suggestions)
        ]
        if unanswered:
            raise UnansweredRowsError(unanswered, user_reply)
        untraced = [
            (row, str(decision.get("given", decision["action"])), why)
            for i, row in enumerate(rows)
            if (decision := decisions.get(i)) is not None
            and (why := untraced_override(user_reply, row, decision))
        ]
        if untraced:
            raise UntracedOverridesError(untraced, user_reply)

    frame_raw = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    by_unit: dict[Unit, dict[str, tuple[int, ReviewRow, dict[str, Any] | None, str]]] = {}
    parts_of: dict[int, list[dict[str, Any]]] = {}
    for i, row in enumerate(rows):
        decision = decisions.get(i)
        if decision is None:
            how = "only candidate"
            if len(row.candidates) > 1:
                how = (
                    "preference"
                    if any(is_preference(st["rule"]) or st["rule"] == "rank_by" for st in row.steps)
                    else "rules"
                )
            chosen = row.chosen
        elif decision["action"] == "exclude":
            chosen, how = None, "excluded by override"
        elif decision["action"] == "all_parts":
            chosen, how = cast("dict[str, Any]", decision["series"]), "all parts together"
            parts_of[i] = cast("list[dict[str, Any]]", decision["parts"])
        elif decision["action"] == "suggestion":
            chosen, how = cast("dict[str, Any]", decision["series"]), "suggestion accepted"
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
                elif row.filtered_out:
                    # Grouped by filter (not by series name), so the flow diagram
                    # keeps one box per reason.
                    filters = sorted(
                        {item.rpartition(", removed by ")[2] for item in row.filtered_out}
                    )
                    problems.append(
                        f"no {label} series left: only one removed by {' and '.join(filters)}"
                    )
                    sources.add("review")
                else:
                    problems.append(f"no {label} series")
                    sources.add("review")
        used: dict[int, str] = {}
        for label, (i, _, chosen, _) in per_role.items():
            if chosen is None:
                continue
            for item in parts_of.get(i, [chosen]):
                if item["manifest_row"] in used:
                    raise ValueError(
                        f"{'/'.join(p for p in unit if p)}: {series_name(item)} is chosen for "
                        f"both {used[item['manifest_row']]} and {label}; one series fills one role"
                    )
                used[item["manifest_row"]] = label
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
            i, _, chosen, how = per_role[role.label]
            assert chosen is not None
            parts = parts_of.get(i, [chosen])
            for number, item in enumerate(parts, start=1):
                source = cast(
                    "dict[str, object]", frame_raw.iloc[int(item["manifest_row"])].to_dict()
                )
                confirmed_row = _confirmed_row(source, role, how)
                if parts_of:
                    confirmed_row["part"] = f"{number} of {len(parts)}" if len(parts) > 1 else ""
                confirmed_rows.append(confirmed_row)

    columns = [*frame_raw.columns, "role", "decided_by", "index_sequence", "index_contrast"]
    columns.extend(["index_plane", *(["part"] if parts_of else [])])
    confirmed = pd.DataFrame(confirmed_rows, columns=pd.Index(columns))
    _check_core_binding(confirmed, roles)
    warnings = _shared_path_warnings(
        confirmed, cast("dict[str, Any]", record.get("index") or {}), frame_raw
    )
    for i, parts in parts_of.items():
        row = rows[i]
        warnings.append(
            f"{_unit_text(row.unit)} {row.role}: {len(parts)} parts kept together as one set "
            f"({_names([_Candidate(p, {}) for p in parts])}). A pipeline that runs once per "
            "series takes each part as its own run; one that reads one series per input needs "
            "the parts merged first"
        )
    from medmcp_cohort.engine.index_upkeep import CONFIRMED_SUFFIXES, archive_previous

    notice = archive_previous(
        folder,
        stem,
        CONFIRMED_SUFFIXES,
        writes=CONFIRMED_SUFFIXES,
        what=f"confirmation of selection '{stem}'",
        current=f"{stem}_confirmed.csv next to this archive folder is the current confirmation",
    )
    confirmed_path = folder / f"{stem}_confirmed.csv"
    confirmed.to_csv(confirmed_path, index=False)

    counts_at_review = {s: sum(r.status == s for r in rows) for s in STATUSES}
    n_units = len(by_unit)
    labels = [role.label for role in roles]
    provenance: dict[str, Any] = {
        CONFIRMATION_MARKER: CONFIRMATION_VERSION,
        "kind": CONFIRMATION_KIND,
        "confirmed_at": now,
        "user_reply": user_reply,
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
        "prefer": record.get("prefer") or [],
        "take_suggestions": take_suggestions,
        "rules": record.get("rules"),
        "roles": record["roles"],
        "role_labels": labels,
        # The same labels under their pre-0.8 name, for cores that still read it.
        "core_role_labels": labels,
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
                for how in (
                    "rules",
                    "preference",
                    "only candidate",
                    "override",
                    "suggestion accepted",
                    "all parts together",
                    "excluded by override",
                )
            },
        },
    }
    provenance_path = folder / f"{stem}_confirmed.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=1, default=str) + "\n", encoding="utf-8"
    )
    record_written(confirmed_path, provenance_path)
    return Confirmation(confirmed_path, provenance_path, provenance, confirmed, notice)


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
    """Every subject-session has exactly one row per role, as the core binds them.

    A role kept as a set of parts (``all_parts``) has one row per part, each
    numbered in the ``part`` column.
    """
    records = cast("list[dict[str, object]]", confirmed.to_dict("records"))
    units: dict[Unit, list[dict[str, object]]] = {}
    for record in records:
        units.setdefault(_unit_of(record), []).append(record)
    for unit, members in units.items():
        for role in roles:
            hits = [m for m in members if core_role_matches(role.label, m)]
            parts = {str(m.get("part", "") or "") for m in hits}
            if len(hits) > 1 and "" not in parts and len(parts) == len(hits):
                continue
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
