"""Find discrepancies in an indexed dataset: one row per finding.

Works on the series index (and the index's own problem list) only; every field
it needs was stored by ``build_series_index``, so no image or sidecar is read
again, unless the opt-in deep check is asked for, which reads every NIfTI file
to the end (:mod:`medmcp_cohort.engine.deep_check`). Each rule compares two
sources that should agree — a name and a header, two sessions of one person, a
series and the rest of its protocol — and reports both values. Nothing is
corrected and nothing is chosen.

An unknown value is never a finding by itself: a rule only fires when both
sides it compares are known.

Severity:

- ``error`` — two headers contradict each other about identity or geometry
  (patient id, sex, age, NIfTI vs its sidecar, qform vs sform). Results built
  on such a series may be wrong.
- ``warning`` — a label, date or series probably needs a human look: a name
  that contradicts the image header, sessions out of order or on one date,
  missing instances, mixed geometry in one series, duplicates, a sequence most
  sessions have but this one lacks, a mask whose grid matches no image of its
  session.
- ``info`` — differences that are often legitimate: protocol outliers,
  placeholder dates, an empty contrast tag, missing or orphaned sidecars, empty
  folders.

Statistics are limited to pandas medians and modes against a stated tolerance.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Final, Literal, cast

import pandas as pd

from medmcp_cohort.engine.dataset_index import (
    EMPTY_TAG,
    SHARED_ID_NOTE,
    col,
    image_time_span,
    natural_key,
    natural_rank,
    rows,
)
from medmcp_cohort.engine.series_rules import (
    AcquisitionParams,
    classify_contrast,
    classify_sequence,
    normalise,
    parameter_conflict,
)

Severity = Literal["error", "warning", "info"]
#: One index row as a plain mapping (pandas row Series are too loosely typed).
Row = dict[str, Any]

FINDING_COLUMNS: Final = (
    "severity",
    "kind",
    "subject_id",
    "session_id",
    "series",
    "path",
    "what",
    "value_a",
    "value_b",
    "action",
)
SEVERITY_ORDER: Final[dict[str, int]] = {"error": 0, "warning": 1, "info": 2}

#: Smallest group of series a protocol comparison is made in.
MIN_PROTOCOL_GROUP: Final = 5
#: Share of a group that may differ before differences count as drift, not outliers.
MAX_OUTLIER_SHARE: Final = 0.2
#: Share of sessions that must hold a sequence before its absence is reported.
MIN_SESSION_SHARE: Final = 0.8
#: Sessions needed before missing sequences are reported at all.
MIN_SESSIONS_FOR_COMPLETENESS: Final = 5
#: Stacks whose centres lie further apart than this cover different anatomy.
DUPLICATE_CENTER_MM: Final = 10.0
#: Largest centre difference (mm) between a mask and its image that is still one
#: grid; the index stores centres rounded to whole millimetres.
MASK_CENTER_TOLERANCE_MM: Final = 1.0
#: Share of rows whose folder name must match the header id before the layout
#: counts as "folder = patient" and mismatches are reported.
MIN_ID_LAYOUT_MATCH: Final = 0.8

# Numeric protocol fields: (label, unit, relative tolerance, absolute tolerance).
_PROTOCOL_NUMERIC: Final[dict[str, tuple[str, str, float, float]]] = {
    "in_plane_mm": ("in-plane voxel size", "mm", 0.25, 0.15),
    "slice_thickness_mm": ("slice thickness", "mm", 0.25, 0.5),
    "tr_ms": ("TR", "ms", 0.30, 2.0),
    "te_ms": ("TE", "ms", 0.30, 3.0),
}
_PROTOCOL_CATEGORICAL: Final[dict[str, str]] = {
    "matrix": "matrix",
    "field_strength_t": "field strength",
}
_NOT_COMPARED: Final = frozenset(
    {"unknown", "other", "localizer", "calibration", "segmentation", "XR"}
)
_DIXON_COMPATIBLE: Final = frozenset({"T1", "T2", "PD", "DIXON"})
_NO_AGENT: Final = frozenset({"none", "no", "off", "0", "n a", "na"})
_ANONYMISED = re.compile(r"anon|unknown|removed|deident|^0+$|^x+$", re.IGNORECASE)

_PLANE_WORDS: Final[dict[str, re.Pattern[str]]] = {
    "axial": re.compile(r"(?<![a-z])(?:ax|axial|tra|trans|transversal|transverse)(?![a-z])"),
    "coronal": re.compile(r"(?<![a-z])(?:cor|coronal|koronar)(?![a-z])"),
    "sagittal": re.compile(r"(?<![a-z])(?:sag|sagittal|sagital)(?![a-z])"),
}
_ACQ_ENTITY = re.compile(r"_acq-([A-Za-z0-9]+)")
_CE_ENTITY = re.compile(r"_ce-([A-Za-z0-9]+)")

# Body regions named by BodyPartExamined and by descriptions.
_REGION_WORDS: Final[dict[str, re.Pattern[str]]] = {
    "head": re.compile(
        r"(?<![a-z])(?:head|brain|skull|cranial|cerebral|iac|iams|schaedel|kopf)(?![a-z])"
    ),
    "cervical": re.compile(r"(?<![a-z])(?:c ?spine|cspine|csp|cervical|hws|neck)(?![a-z])"),
    "thoracic": re.compile(r"(?<![a-z])(?:t ?spine|tspine|tsp|thoracic spine|bws)(?![a-z])"),
    "lumbar": re.compile(r"(?<![a-z])(?:l ?spine|lspine|lsp|lumbar|lws)(?![a-z])"),
    "chest": re.compile(r"(?<![a-z])(?:chest|thorax|lung|lungs)(?![a-z])"),
    "abdomen": re.compile(r"(?<![a-z])(?:abdomen|abd|liver|kidney|abdominal)(?![a-z])"),
    "pelvis": re.compile(r"(?<![a-z])(?:pelvis|hip|hips|becken|prostate)(?![a-z])"),
    "extremity": re.compile(
        r"(?<![a-z])(?:knee|ankle|foot|feet|shoulder|elbow|wrist|hand)(?![a-z])"
    ),
}
# Neighbouring regions: a series may show both, so a mismatch there is not obvious.
_ADJACENT: Final = frozenset(
    frozenset(pair)
    for pair in (
        ("head", "cervical"),
        ("cervical", "thoracic"),
        ("thoracic", "lumbar"),
        ("lumbar", "pelvis"),
        ("thoracic", "chest"),
        ("chest", "abdomen"),
        ("abdomen", "pelvis"),
        ("lumbar", "abdomen"),
    )
)

_ACTIONS: Final[dict[str, str]] = {
    "sequence_name_vs_content": (
        "Open the series and decide which label is right; rename or relabel it."
    ),
    "plane_name_vs_orientation": (
        "Check the orientation in a viewer; the plane column follows the header geometry."
    ),
    "contrast_name_vs_tag": (
        "Confirm with the protocol whether contrast was given; the contrast column "
        "follows the evidence shown."
    ),
    "body_part_vs_description": (
        "Check which body region the series shows; one of the two fields is wrong."
    ),
    "body_part_vs_pixels": (
        "Look at the series: the header or name may be wrong, or the image model may be."
    ),
    "pixel_hint": (
        "A suggestion from an image model, not a label: look at the series and relabel "
        "only after checking; the index keeps the header value."
    ),
    "subject_id_vs_header": "Confirm which person this series belongs to before using it.",
    "shared_patient_id": (
        "Confirm that the split subjects are different people (the clinical table or the "
        "export log tells); if they are one person, merge their subject ids before analysis."
    ),
    "session_order_vs_dates": (
        "Renumber the sessions or correct the dates; session_index follows the dates."
    ),
    "same_date_sessions": "Check whether these are one visit split in two folders.",
    "same_date_studies_merged": (
        "Check whether these studies are one visit or separate exams (e.g. pre- and "
        "intra-operative); the study_description column of the index tells them apart."
    ),
    "same_date_studies_kept_apart": (
        "Check that these are separate exams; they share a session_date and a visit_id, "
        "so count visits by visit_id if one visit is meant."
    ),
    "invalid_session_date": (
        "Correct the session label or take the date from the clinical table; the "
        "session has no date."
    ),
    "sex_differs": "Check which value is right; the series may belong to different people.",
    "age_backwards": (
        "Check the dates and the age fields; the series may belong to different people."
    ),
    "placeholder_date": "Take the visit date from the clinical table, or ask who holds it.",
    "protocol_outlier": "Decide whether this series may be pooled with the others of its protocol.",
    "missing_sequence": "Check whether the scan was not acquired or not exported.",
    "image_without_sidecar": (
        "Re-export the series with its JSON sidecar (dcm2niix -b y) if dates or "
        "parameters are needed."
    ),
    "sidecar_without_image": "Find the missing image or remove the orphaned sidecar.",
    "empty_folder": "Check whether data is missing from this folder.",
    "archive_not_indexed": "Extract the archive and index the extracted folder.",
    "no_images": "Point to the folder that holds the images; this one holds only tables.",
    "missing_instances": (
        "Re-export the series; images are missing between the first and last instance."
    ),
    "mixed_orientation": (
        "Check whether the series holds several stacks; split it before 3D processing."
    ),
    "irregular_slice_spacing": (
        "Check for gaps or several stacks; resampling will interpolate across them."
    ),
    "duplicate_series": "Count the acquisition once and decide which copy to keep; nothing "
    "was removed.",
    "repeated_series": (
        "Choose which acquisition to use (review_selection lists them with their facts and "
        "asks); nothing was removed."
    ),
    "nifti_vs_sidecar": (
        "The NIfTI and its sidecar disagree; re-convert from DICOM or correct the sidecar."
    ),
    "qform_sform_mismatch": (
        "The two NIfTI affines disagree; tools may place the image differently."
    ),
    "damaged_file": (
        "Re-export or re-copy the file from the source; its image data is incomplete or "
        "corrupt and must not be used as it is."
    ),
    "non_finite_voxels": (
        "Check how the image was made; NaN or infinite voxels break statistics and most tools."
    ),
    "missing_geometry": (
        "Re-export the series with its geometry; without it the plane and slice order "
        "are unknown and 3D processing is not possible."
    ),
    "text_encoding": (
        "Check the text in a DICOM viewer; names may show wrong characters (the "
        "SpecificCharacterSet does not match, or the value is longer than allowed)."
    ),
    "split_series": (
        "Check whether these series are one acquisition; merge them before 3D processing if so."
    ),
    "shared_series_uid": (
        "Separate the series (by SeriesNumber or description) before using them; the index "
        "shows them as one row."
    ),
    "mixed_matrix": "Check whether the series holds several acquisitions; split it before use.",
    "invalid_scaling": (
        "Re-convert or fix scl_slope / scl_inter; readers disagree on how to scale these voxels."
    ),
    "degenerate_affine": (
        "Re-convert the image with its orientation; its voxel positions are undefined."
    ),
    "raw_dicom": (
        "Nothing to do unless other tools fail to read these files; they lack the preamble."
    ),
    "empty_file": "Find the missing content; the file is empty.",
    "split_patient_id": (
        "Check whether these subjects are one person; merge their ids before counting "
        "people or pairing visits if so."
    ),
    "missing_series_uid": (
        "Check that the grouped instances belong together; without a SeriesInstanceUID they "
        "were grouped by folder and header fields."
    ),
    "unsupported_image_format": (
        "Convert the image to NIfTI if it is needed (e.g. mrconvert, 3dAFNItoNIFTI); it is "
        "not in the index."
    ),
    "unrecognised_file": "Check what the file is; it sits among DICOM files but is not one.",
    "implausible_date": (
        "Check the date in the source; a date in the future is wrong or synthetic, and "
        "intervals computed from it are meaningless."
    ),
    "acquired_apart_from_study": (
        "Check whether each acquisition day is a visit of its own (e.g. radiotherapy "
        "fractions); the index keeps them in the session of their study."
    ),
    "mask_slice_stack": (
        "Pair the picture slices with their series by slice order (or convert them to one "
        "NIfTI mask) before using them as a segmentation."
    ),
    "mask_grid_mismatch": (
        "Check which image the mask was drawn on; resample or re-export it onto that image's "
        "grid before using it as a segmentation."
    ),
    "symlink_loop": "Remove or fix the symlink; it points back to a folder above it.",
    "symlink_not_followed": (
        "Index the folder the symlink points to separately if its images belong to this dataset."
    ),
}

#: Notes in an index row's ``problems`` that become findings: pattern, severity, kind.
_ROW_NOTES: Final[tuple[tuple[re.Pattern[str], Severity, str], ...]] = (
    (re.compile(r"damaged instances \([^;]*"), "error", "damaged_file"),
    (re.compile(r"truncated[^;]*"), "error", "damaged_file"),
    (re.compile(r"degenerate affine[^;]*"), "error", "degenerate_affine"),
    (
        re.compile(r"no ImageOrientationPatient[^;]*|no ImagePositionPatient[^;]*"),
        "warning",
        "missing_geometry",
    ),
    (re.compile(r"one stack split over[^;]*"), "warning", "split_series"),
    (
        re.compile(r"instances of one SeriesInstanceUID disagree[^;]*"),
        "warning",
        "shared_series_uid",
    ),
    (re.compile(r"mixed matrix sizes in one series[^;]*"), "warning", "mixed_matrix"),
    (re.compile(r"date \S+ lies in the future[^;]*"), "warning", "implausible_date"),
    (
        re.compile(r"acquired \S+ \([+-]\d+ days from StudyDate[^;]*"),
        "info",
        "acquired_apart_from_study",
    ),
    (re.compile(r"invalid scaling[^;]*"), "warning", "invalid_scaling"),
    (
        re.compile(
            r"\w+ holds non-ASCII bytes[^;]*|\w+ is not valid UTF-8[^;]*|"
            r"\w+ has \d+ characters \(LO allows[^;]*"
        ),
        "info",
        "text_encoding",
    ),
    (re.compile(r"\d+ file\(s\) without DICOM preamble[^;]*"), "info", "raw_dicom"),
    (re.compile(r"no SeriesInstanceUID[^;]*"), "warning", "missing_series_uid"),
    (
        re.compile(r"possibly one person under several PatientIDs[^;]*"),
        "warning",
        "split_patient_id",
    ),
)


@dataclass
class CheckResult:
    """Findings of :func:`check_index`.

    Attributes:
        findings: One row per finding, columns :data:`FINDING_COLUMNS`, sorted
            by severity.
        protocol_notes: One sentence per sequence group whose protocol varies
            too much for single outliers (drift, several vendors ...).
        n_series_checked: Series in the (filtered) index.
    """

    findings: pd.DataFrame
    protocol_notes: list[str] = field(default_factory=lambda: [])
    n_series_checked: int = 0


class _Collector:
    """Accumulates findings as plain records."""

    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def add(
        self,
        severity: Severity,
        kind: str,
        what: str,
        *,
        row: Row | None = None,
        subject: object = "",
        session: object = "",
        series: object = "",
        path: object = "",
        value_a: object = "",
        value_b: object = "",
    ) -> None:
        if row is not None:
            subject, session = row["subject_id"], row["session_id"]
            series = row["series_description"] or Path(str(row["path"])).name
            path = row["path"]
        self.records.append(
            {
                "severity": severity,
                "kind": kind,
                "subject_id": subject,
                "session_id": session,
                "series": series,
                "path": path,
                "what": what,
                "value_a": value_a,
                "value_b": value_b,
                "action": _ACTIONS.get(kind, ""),
            }
        )


def _each(frame: pd.DataFrame) -> Iterable[Row]:
    return cast("list[Row]", frame.to_dict("records"))


def _images(frame: pd.DataFrame) -> pd.DataFrame:
    """Anatomical image series: no localizers, masks or non-image objects."""
    return rows(frame, (col(frame, "object_kind") == "image") & ~col(frame, "is_localizer"))


def _params(row: Row) -> AcquisitionParams:
    def number(key: str) -> float | None:
        value = row[key]
        return None if pd.isna(value) else float(value)

    return AcquisitionParams(
        tr_ms=number("tr_ms"),
        te_ms=number("te_ms"),
        ti_ms=number("ti_ms"),
        scanning_sequence=str(row["scanning_sequence"]),
    )


def _compatible(a: str, b: str) -> bool:
    return a == b or ({a, b} <= _DIXON_COMPATIBLE and "DIXON" in {a, b})


# --------------------------------------------------------------------------- #
# Name vs content
# --------------------------------------------------------------------------- #


def _name_label(row: Row) -> tuple[str, str]:
    """Sequence named by the file or series name alone, and where it came from."""
    if row["input_kind"] == "dicom":
        texts = [("description", str(row["series_description"]))]
        if not row["series_description"]:
            texts.append(("protocol", str(row["protocol_name"])))
        label = classify_sequence(texts, modality="MR").label
        return label, f"series description '{row['series_description'] or row['protocol_name']}'"
    if row["bids_suffix"]:
        return classify_sequence([], bids_suffix=str(row["bids_suffix"])).label, (
            f"BIDS suffix '{row['bids_suffix']}'"
        )
    if row["name_text"]:
        label = classify_sequence([("filename", str(row["name_text"]))]).label
        return label, f"file name '{row['name_text']}'"
    return "unknown", ""


def _check_sequence_names(images: pd.DataFrame, out: _Collector) -> None:
    mr = rows(images, col(images, "modality").isin(["MR", ""]))
    for row in _each(mr):
        name, source = _name_label(row)
        if name in _NOT_COMPARED:
            continue
        params = _params(row)
        reasons: list[str] = []
        content: list[str] = []
        if row["input_kind"] != "dicom" and row["series_description"]:
            described = classify_sequence(
                [("description", str(row["series_description"]))], modality="MR", params=params
            ).label
            if described not in _NOT_COMPARED and not _compatible(name, described):
                reasons.append(f"SeriesDescription '{row['series_description']}' says {described}")
                content.append(described)
        conflict = parameter_conflict(name, params)
        if conflict is not None:
            reasons.append(conflict)
            content.append(conflict)
        if reasons:
            out.add(
                "warning",
                "sequence_name_vs_content",
                f"{source} says {name}, but " + "; ".join(reasons),
                row=row,
                value_a=name,
                value_b="; ".join(content),
            )


def _named_planes(row: Row) -> set[str]:
    texts = [str(row["series_description"]), str(row["name_text"])]
    entity = _ACQ_ENTITY.search(Path(str(row["path"])).name)
    if entity is not None:
        texts.append(entity.group(1))
    text = normalise(" ".join(texts))
    return {plane for plane, pattern in _PLANE_WORDS.items() if pattern.search(text)}


def _check_plane_names(images: pd.DataFrame, out: _Collector) -> None:
    for row in _each(images):
        plane = str(row["plane"])
        if plane not in {"axial", "coronal", "sagittal", "oblique"}:
            continue
        named = _named_planes(row)
        if len(named) != 1:
            continue
        said = next(iter(named))
        actual = str(row["plane_nearest"]) if plane == "oblique" else plane
        if actual == said:
            continue
        geometry = (
            f"oblique ({row['obliquity_deg']}° off), nearest plane {actual}"
            if plane == "oblique"
            else f"{plane} ({row['obliquity_deg']}° off)"
            if not pd.isna(row["obliquity_deg"]) and row["obliquity_deg"] != ""
            else plane
        )
        out.add(
            "warning",
            "plane_name_vs_orientation",
            f"name says {said}, image orientation says {geometry}",
            row=row,
            value_a=said,
            value_b=plane,
        )


def _check_contrast_names(images: pd.DataFrame, out: _Collector) -> None:
    for row in _each(images):
        agent = str(row["contrast_agent"])
        if not agent:
            continue  # tag absent: nothing to compare with
        entity = _CE_ENTITY.search(Path(str(row["path"])).name)
        texts = [("description", str(row["series_description"]))]
        if not row["series_description"]:
            texts += [("protocol", str(row["protocol_name"])), ("filename", str(row["name_text"]))]
        named, evidence = classify_contrast(
            texts,
            modality=str(row["modality"]),
            sequence=str(row["sequence"]),
            ce_entity=entity.group(1) if entity else "",
        )
        empty = agent == EMPTY_TAG
        says_none = normalise(agent) in _NO_AGENT
        if named == "yes" and (empty or says_none):
            out.add(
                "info" if empty else "warning",
                "contrast_name_vs_tag",
                f"name says contrast ({evidence}), but ContrastBolusAgent is "
                + ("present and empty" if empty else f"'{agent}'"),
                row=row,
                value_a="contrast",
                value_b=agent,
            )
        elif named == "no" and not empty and not says_none:
            out.add(
                "warning",
                "contrast_name_vs_tag",
                f"name says no contrast ({evidence}), but ContrastBolusAgent is '{agent}'",
                row=row,
                value_a="no contrast",
                value_b=agent,
            )


def _region(text: str) -> str | None:
    found = {name for name, pattern in _REGION_WORDS.items() if pattern.search(normalise(text))}
    return next(iter(found)) if len(found) == 1 else None


def stated_region(row: Mapping[str, object]) -> str | None:
    """Body region the header (BodyPartExamined) or the series name states, if one."""
    return _region(str(row.get("body_part", "") or "")) or _region(
        f"{row.get('series_description', '') or ''} {row.get('protocol_name', '') or ''}"
    )


def _check_body_part(images: pd.DataFrame, out: _Collector) -> None:
    for row in _each(rows(images, col(images, "body_part") != "")):
        tagged = _region(str(row["body_part"]))
        described = _region(f"{row['series_description']} {row['protocol_name']}")
        if tagged is None or described is None or tagged == described:
            continue
        if frozenset({tagged, described}) in _ADJACENT:
            continue
        out.add(
            "warning",
            "body_part_vs_description",
            f"BodyPartExamined '{row['body_part']}' ({tagged}) vs description "
            f"'{row['series_description']}' ({described})",
            row=row,
            value_a=row["body_part"],
            value_b=row["series_description"],
        )


# --------------------------------------------------------------------------- #
# Identity and dates
# --------------------------------------------------------------------------- #


# Header region (as _region names it) → pixel regions it can look like. An axial
# thoracic-spine slice shows the chest, a cervical spine the neck; only a
# mismatch outside these is a finding.
_PIXEL_COMPATIBLE: Final[dict[str, frozenset[str]]] = {
    "head": frozenset({"head", "neck"}),
    "cervical": frozenset({"spine", "neck", "head"}),
    "thoracic": frozenset({"spine", "chest", "heart", "abdomen"}),
    "lumbar": frozenset({"spine", "abdomen", "pelvis"}),
    "chest": frozenset({"chest", "heart", "breast", "spine", "abdomen"}),
    "abdomen": frozenset({"abdomen", "pelvis", "chest", "spine"}),
    "pelvis": frozenset({"pelvis", "abdomen", "spine", "extremity"}),
    "extremity": frozenset({"extremity", "pelvis"}),
}
#: Pixel guesses below this are never findings.
_PIXEL_FINDING_P: Final = 0.9


def _check_pixel_regions(
    images: pd.DataFrame, pixels: pd.DataFrame | None, out: _Collector
) -> None:
    """Header or description says one body region, the pixels clearly another."""
    if pixels is None or not len(pixels):
        return
    by_uid = {str(r["series_uid"]): r for r in pixels.to_dict("records") if str(r["series_uid"])}
    by_path = {str(r["path"]): r for r in pixels.to_dict("records")}
    for row in _each(images):
        px = by_uid.get(str(row["series_uid"])) or by_path.get(str(row["path"]))
        if px is None or str(px.get("status")) != "ok":
            continue
        p = float(px.get("pixel_region_p") or 0)
        seen = str(px.get("pixel_region") or "")
        if p < _PIXEL_FINDING_P or not seen:
            continue
        stated = stated_region(row)
        if stated is None or seen in _PIXEL_COMPATIBLE.get(stated, frozenset({stated})):
            continue
        out.add(
            "warning",
            "body_part_vs_pixels",
            f"header/description says {stated}, the image looks like {seen} (p={p:.2f})",
            row=row,
            value_a=row["body_part"] or row["series_description"],
            value_b=f"{seen} (image)",
        )


def _check_pixel_hints(images: pd.DataFrame, hints: pd.DataFrame | None, out: _Collector) -> None:
    """What ``pixel_second_opinion`` suggests where the header says nothing (info)."""
    if hints is None or not len(hints):
        return
    from medmcp_cohort.engine.pixels import hint_text

    records = cast("list[dict[str, object]]", hints.to_dict("records"))
    by_uid = {str(r["series_uid"]): r for r in records if str(r.get("series_uid", ""))}
    by_path = {str(r["path"]): r for r in records}
    for row in _each(images):
        hint = by_uid.get(str(row["series_uid"])) or by_path.get(str(row["path"]))
        if hint is None:
            continue
        sequence = str(hint.get("pixel_sequence_hint", "") or "")
        region = str(hint.get("pixel_region", "") or "")
        if not sequence and not (region and not str(hint.get("header_region", "") or "")):
            continue
        out.add(
            "info",
            "pixel_hint",
            hint_text(hint),
            row=row,
            value_a=row["sequence"] if sequence else "(no body region)",
            value_b=f"{sequence or region} (pixels, unverified)",
        )


def _id_key(text: object) -> str:
    value = str(text).strip().lower()
    value = value.removeprefix("sub-")
    return re.sub(r"[^a-z0-9]", "", value)


def _check_subject_ids(frame: pd.DataFrame, dataset_dir: Path | None, out: _Collector) -> None:
    """Compare the folder-derived subject with the PatientID in the header."""
    usable = rows(
        frame,
        (col(frame, "header_patient_id") != "")
        & ~col(frame, "header_patient_id").str.contains(_ANONYMISED),
    )
    if usable.empty:
        return
    # A header value shared by several subjects is a placeholder, not an id.
    owners = cast("pd.Series", usable.groupby("header_patient_id")["subject_id"].nunique())
    shared = {str(key) for key, count in owners.items() if int(count) >= 3}
    usable = rows(usable, ~col(usable, "header_patient_id").isin(list(shared)))
    candidates: list[tuple[str, pd.Series]] = []
    nifti = rows(usable, col(usable, "input_kind") != "dicom")
    if len(nifti):
        folder = col(nifti, "subject_id").str.split("/").str[-1]
        candidates.append(("nifti", folder))
    dicom = rows(usable, col(usable, "input_kind") == "dicom")
    if len(dicom) and dataset_dir is not None:
        root = dataset_dir
        parts = [_relative_parts(str(path), root) for path in col(dicom, "path")]
        best: pd.Series | None = None
        best_rate = 0.0
        for depth in (0, 1, 2):
            folder = pd.Series(
                [items[depth] if len(items) > depth else "" for items in parts], index=dicom.index
            )
            rate = float(
                (folder.map(_id_key) == col(dicom, "header_patient_id").map(_id_key)).mean()
            )
            if rate > best_rate:
                best, best_rate = folder, rate
        if best is not None:
            candidates.append(("dicom", best))
    for kind, folder in candidates:
        part = rows(usable, col(usable, "input_kind") != "dicom") if kind == "nifti" else dicom
        match = folder.map(_id_key) == col(part, "header_patient_id").map(_id_key)
        if len(part) < 3 or float(match.mean()) < MIN_ID_LAYOUT_MATCH:
            continue  # folder names are not patient ids in this layout
        wrong = rows(part.assign(_folder=folder), ~match)
        for key, group in wrong.groupby(["subject_id", "session_id", "header_patient_id"]):
            subject, session, header = cast("tuple[str, str, str]", key)
            first = group.iloc[0]
            out.add(
                "error",
                "subject_id_vs_header",
                f"folder says subject '{first['_folder']}', PatientID in the "
                f"{'sidecar' if kind == 'nifti' else 'DICOM header'} is '{header}' "
                f"({len(group)} series)",
                subject=subject,
                session=session,
                series=first["series_description"] or Path(str(first["path"])).name,
                path=first["path"],
                value_a=first["_folder"],
                value_b=header,
            )


def _check_shared_ids(frame: pd.DataFrame, out: _Collector) -> None:
    """One finding per PatientID the index split because it carried several people."""
    pattern = re.compile(rf"{SHARED_ID_NOTE} '(?P<id>[^']*)'[^;]*by (?P<key>[A-Za-z ]+)")
    shared = rows(frame, col(frame, "problems").str.contains(SHARED_ID_NOTE, regex=False))
    notes: dict[str, tuple[str, str, list[str]]] = {}
    for problems, subject in zip(shared["problems"], shared["subject_id"], strict=True):
        match = pattern.search(str(problems))
        if match is None:
            continue
        text = str(problems)[match.start() : match.end()]
        entry = notes.setdefault(match.group("id"), (text, match.group("key"), []))
        if str(subject) not in entry[2]:
            entry[2].append(str(subject))
    for header, (text, key, subjects) in notes.items():
        out.add(
            "error",
            "shared_patient_id",
            f"{text}: series of different people carried one id",
            subject=", ".join(sorted(subjects, key=natural_key)),
            value_a=header,
            value_b=key,
        )


def _relative_parts(path: str, root: Path) -> tuple[str, ...]:
    try:
        return Path(path).relative_to(root).parts
    except ValueError:
        return Path(path).parts


def _distinct_values(values: pd.Series) -> list[str]:
    return sorted({str(value) for value in values if str(value)})


def _sessions(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per subject-session with its date, label rank, sex and age values."""
    assigned = rows(frame, col(frame, "session_id") != "")
    table = (
        assigned.groupby(["subject_id", "session_id"], sort=False)
        .agg(
            input_kind=("input_kind", "first"),
            session_date=("session_date", "first"),
            sexes=("sex", _distinct_values),
            age=("age_at_scan", "min"),
        )
        .reset_index()
    )
    table["_label_rank"] = natural_rank(col(table, "session_id"))
    return table


def _study_key(description: object) -> str:
    """StudyDescription with case and punctuation ignored (``MRI_L_Spine`` = ``MRI LSpine``)."""
    return re.sub(r"[^a-z0-9]+", "", str(description).lower())


def _span_text(span: tuple[str, str] | None) -> str:
    return "?" if span is None else f"{span[0]}-{span[1]}"


def _check_same_date_studies(frame: pd.DataFrame, out: _Collector) -> None:
    """Report DICOM sessions that hold several studies which may be separate exams.

    A DICOM session is one exam: same-day studies stay merged when they are one
    exam stored as several studies, a copy or a fragment. When two merged
    studies still have different StudyDescriptions and the scan times of their
    image series do not interleave, they may be separate exams; the session is
    reported (the index splits such studies, so this only fires on an index built
    by older rules or on copies). Studies the index kept apart are reported as
    info.
    """
    dicom = rows(
        frame,
        (col(frame, "input_kind") == "dicom")
        & (col(frame, "session_id") != "")
        & (col(frame, "study_uid") != ""),
    )
    for key, group in dicom.groupby(["subject_id", "session_id"], sort=False):
        subject, session = cast("tuple[str, str]", key)
        studies = list(dict.fromkeys(col(group, "study_uid")))
        if len(studies) < 2:
            continue
        parts = {uid: rows(group, col(group, "study_uid") == uid) for uid in studies}
        described = {
            uid: next((str(d) for d in col(part, "study_description") if str(d)), "")
            for uid, part in parts.items()
        }
        spans = {uid: image_time_span(part) for uid, part in parts.items()}
        apart: set[str] = set()
        for i, first in enumerate(studies):
            for second in studies[i + 1 :]:
                a, b = spans[first], spans[second]
                if (
                    _study_key(described[first]) != _study_key(described[second])
                    and a is not None
                    and b is not None
                    and (a[1] < b[0] or b[1] < a[0])
                ):
                    apart |= {first, second}
        if not apart:
            continue
        listed = "; ".join(
            f"'{described[uid] or '(no description)'}' {_span_text(spans[uid])}"
            for uid in studies
            if uid in apart
        )
        out.add(
            "warning",
            "same_date_studies_merged",
            f"{len(studies)} studies on one date were merged into one session; studies with "
            f"different descriptions and scan times that do not interleave: {listed}",
            subject=subject,
            session=session,
            series=", ".join(sorted({described[uid] for uid in apart})),
            value_a=len(studies),
            value_b=", ".join(sorted({described[uid] for uid in apart})),
        )
    kept = rows(dicom, col(dicom, "problems").str.contains("same-date studies kept apart"))
    for subject, group in kept.groupby("subject_id", sort=False):
        ordered = group.sort_values("session_index", kind="stable")
        names = ", ".join(dict.fromkeys(map(str, col(ordered, "session_id"))))
        out.add(
            "info",
            "same_date_studies_kept_apart",
            f"sessions {names} share one date but are separate exams (different study "
            "descriptions or scanners, scan times that do not interleave), so they were kept "
            "apart; visit_id still groups them as one day",
            subject=subject,
            session=names,
            value_a=names,
            value_b=str(col(group, "session_date").iloc[0]),
        )


def _check_dates(frame: pd.DataFrame, out: _Collector) -> None:
    sessions = _sessions(frame)
    for subject, group in sessions.groupby("subject_id", sort=False):
        labelled = rows(group, col(group, "input_kind") != "dicom")
        dated = rows(labelled, col(labelled, "session_date") != "")
        if len(dated) >= 2:
            records = dated.sort_values("_label_rank", kind="stable").to_dict("records")
            for earlier, later in pairwise(records):
                if str(later["session_date"]) < str(earlier["session_date"]):
                    out.add(
                        "warning",
                        "session_order_vs_dates",
                        f"{earlier['session_id']} is dated {earlier['session_date']}, after "
                        f"{later['session_id']} dated {later['session_date']}",
                        subject=subject,
                        session=f"{earlier['session_id']}, {later['session_id']}",
                        value_a=f"{earlier['session_id']}={earlier['session_date']}",
                        value_b=f"{later['session_id']}={later['session_date']}",
                    )
            repeated = dated[dated.duplicated("session_date", keep=False)]
            for date, same in repeated.groupby("session_date"):
                names = ", ".join(sorted(map(str, same["session_id"]), key=natural_key))
                out.add(
                    "warning",
                    "same_date_sessions",
                    f"sessions {names} are all dated {date}",
                    subject=subject,
                    session=names,
                    value_a=names,
                    value_b=date,
                )
        sexes = sorted({sex for values in group["sexes"] for sex in values})
        if len(sexes) > 1:
            detail = "; ".join(
                f"{record['session_id']}: {'/'.join(record['sexes'])}"
                for record in group.to_dict("records")
                if record["sexes"]
            )
            out.add(
                "error",
                "sex_differs",
                f"sex differs between sessions ({detail})",
                subject=subject,
                value_a=sexes[0],
                value_b=sexes[1],
            )
        aged = rows(group, (col(group, "session_date") != "") & col(group, "age").notna())
        if len(aged) >= 2:
            records = aged.sort_values("session_date").to_dict("records")
            for earlier, later in pairwise(records):
                if float(later["age"]) < float(earlier["age"]) - 0.5:
                    out.add(
                        "error",
                        "age_backwards",
                        f"age {later['age']:g} at {later['session_id']} ({later['session_date']}) "
                        f"is lower than {earlier['age']:g} at {earlier['session_id']} "
                        f"({earlier['session_date']})",
                        subject=subject,
                        session=f"{earlier['session_id']}, {later['session_id']}",
                        value_a=earlier["age"],
                        value_b=later["age"],
                    )
    invalid = rows(frame, col(frame, "problems").str.contains("invalid date in session label"))
    for key, group in invalid.groupby(["subject_id", "session_id"]):
        subject, session = cast("tuple[str, str]", key)
        note = re.search(r"invalid date in session label [^;]*", " ".join(group["problems"]))
        out.add(
            "warning",
            "invalid_session_date",
            f"{note.group(0) if note else 'invalid date in session label'}; the session has "
            "no usable date",
            subject=subject,
            session=session,
            value_a=session,
        )
    placeholder = rows(frame, col(frame, "problems").str.contains("placeholder date"))
    for key, group in placeholder.groupby(["subject_id", "session_id"]):
        subject, session = cast("tuple[str, str]", key)
        note = re.search(r"placeholder date [0-9-]+", " ".join(group["problems"]))
        out.add(
            "info",
            "placeholder_date",
            f"{note.group(0) if note else 'placeholder date'} in {len(group)} series; the "
            "session has no usable date",
            subject=subject,
            session=session,
        )


# --------------------------------------------------------------------------- #
# Protocol consistency
# --------------------------------------------------------------------------- #


def _protocol_frame(images: pd.DataFrame) -> pd.DataFrame:
    original = rows(
        images,
        ~col(images, "is_derived")
        & col(images, "modality").isin(["MR", "CT"])
        & ~col(images, "sequence").isin(list(_NOT_COMPARED)),
    ).copy()
    voxels = original[["voxel_x_mm", "voxel_y_mm", "voxel_z_mm"]].astype(float)
    # The two smallest voxel sizes are in-plane; their mean is the in-plane size.
    smallest = pd.DataFrame(
        [sorted(values)[:2] for values in voxels.to_numpy().tolist()], index=original.index
    )
    original["in_plane_mm"] = smallest.mean(axis=1) if len(original) else []
    plane = col(original, "plane").where(
        col(original, "plane") != "oblique", col(original, "plane_nearest")
    )
    original["_group"] = (
        col(original, "modality")
        + " "
        + col(original, "sequence")
        + col(original, "contrast").map({"yes": "+contrast"}).fillna("")
        + " "
        + plane
    )
    if col(original, "collection").ne("").any():
        original["_group"] = col(original, "collection") + ": " + col(original, "_group")
    return original


def _check_protocol(images: pd.DataFrame, out: _Collector, notes: list[str]) -> None:
    protocol = _protocol_frame(images)
    for group_name, group in protocol.groupby("_group", sort=True):
        if len(group) < MIN_PROTOCOL_GROUP:
            continue
        reasons: dict[object, list[str]] = {}
        for column, (label, unit, relative, absolute) in _PROTOCOL_NUMERIC.items():
            values = col(group, column).astype(float).dropna()
            if len(values) < MIN_PROTOCOL_GROUP:
                continue
            median = float(values.median())
            tolerance = max(absolute, relative * abs(median))
            outlying = cast("pd.Series", values[(values - median).abs() > tolerance])
            if outlying.empty:
                continue
            if len(outlying) / len(values) > MAX_OUTLIER_SHARE:
                notes.append(
                    f"{group_name}: {label} varies (median {median:.4g} {unit}, "
                    f"{len(outlying)} of {len(values)} series outside ±{tolerance:.4g} {unit}, "
                    f"range {values.min():.4g}-{values.max():.4g} {unit})"
                )
                continue
            for index, value in outlying.items():
                reasons.setdefault(index, []).append(
                    f"{label} {value:.4g} {unit} vs median {median:.4g} {unit}"
                )
        for column, label in _PROTOCOL_CATEGORICAL.items():
            texts = col(group, column).astype(str).replace({"nan": "", "<NA>": ""})
            values = cast("pd.Series", texts[texts != ""])
            if len(values) < MIN_PROTOCOL_GROUP:
                continue
            counts = values.value_counts()
            if len(counts) < 2:
                continue
            mode, share = str(counts.index[0]), float(counts.iloc[0]) / len(values)
            if share < 1 - MAX_OUTLIER_SHARE:
                tally = ", ".join(f"{key} x{count}" for key, count in counts.head(4).items())
                notes.append(f"{group_name}: {label} varies ({tally})")
                continue
            for index, value in cast("pd.Series", values[values != mode]).items():
                reasons.setdefault(index, []).append(f"{label} {value} vs {mode} in the others")
        vendors = (
            col(group, "manufacturer").str.strip() + " " + col(group, "model").str.strip()
        ).str.strip()
        vendor_counts = vendors[vendors != ""].value_counts()
        if len(vendor_counts) > 1:
            tally = ", ".join(f"{key} x{count}" for key, count in vendor_counts.head(4).items())
            more = f" and {len(vendor_counts) - 4} more" if len(vendor_counts) > 4 else ""
            notes.append(f"{group_name}: {len(vendor_counts)} scanner models ({tally}{more})")
        for index, items in reasons.items():
            row = cast("Row", group.loc[index].to_dict())
            out.add(
                "info",
                "protocol_outlier",
                f"differs from the other {len(group) - 1} series of {group_name}: "
                + "; ".join(items),
                row=row,
                value_a="; ".join(items),
                value_b=f"{group_name} (n={len(group)})",
            )


# --------------------------------------------------------------------------- #
# Completeness and series integrity
# --------------------------------------------------------------------------- #


def _check_missing_sequences(images: pd.DataFrame, out: _Collector) -> None:
    assigned = rows(images, col(images, "session_id") != "")
    keyed = assigned.assign(_collection=col(assigned, "collection"))
    for collection, part in keyed.groupby("_collection", sort=True):
        sessions = part[["subject_id", "session_id"]].drop_duplicates()
        if len(sessions) < MIN_SESSIONS_FOR_COMPLETENESS:
            continue
        holding: dict[str, set[tuple[str, str]]] = {}
        for record in part[["sequence", "subject_id", "session_id"]].itertuples(index=False):
            holding.setdefault(str(record[0]), set()).add((str(record[1]), str(record[2])))
        all_sessions = {
            (str(subject), str(session))
            for subject, session in zip(sessions["subject_id"], sessions["session_id"], strict=True)
        }
        for sequence, present in holding.items():
            if str(sequence) in _NOT_COMPARED:
                continue
            share = len(present) / len(all_sessions)
            if share < MIN_SESSION_SHARE or share == 1:
                continue
            for subject, session in sorted(all_sessions - present):
                out.add(
                    "warning",
                    "missing_sequence",
                    f"no {sequence} in this session, although {len(present)} of "
                    f"{len(all_sessions)} sessions"
                    + (f" in {collection}" if collection else "")
                    + " have one",
                    subject=subject,
                    session=session,
                    value_a=sequence,
                    value_b=f"{share:.0%} of sessions",
                )


def _check_series_integrity(images: pd.DataFrame, out: _Collector) -> None:
    gaps = rows(images, col(images, "instance_gaps").fillna(0) > 0)
    for row in _each(gaps):
        out.add(
            "warning",
            "missing_instances",
            f"{int(row['instance_gaps'])} InstanceNumbers missing between the first and the "
            f"last of {row['n_slices']} instances (images not exported, or vendor numbering "
            "across echoes or b-values)",
            row=row,
            value_a=int(row["instance_gaps"]),
            value_b=row["n_slices"],
        )
    mixed = rows(images, col(images, "n_orientations").fillna(1) > 1)
    for row in _each(mixed):
        out.add(
            "warning",
            "mixed_orientation",
            f"instances lie in {int(row['n_orientations'])} different planes: "
            f"{row['plane_evidence']}",
            row=row,
            value_a=int(row["n_orientations"]),
            value_b=row["plane"],
        )
    spread = col(images, "slice_spacing_spread_mm").astype(float)
    spacing = col(images, "voxel_z_mm").astype(float)
    irregular = rows(images, (spread > 0.1) & (spread > 0.1 * spacing))
    for row in _each(irregular):
        out.add(
            "info",
            "irregular_slice_spacing",
            f"distance between neighbouring slices varies by {row['slice_spacing_spread_mm']} mm "
            f"(median {row['voxel_z_mm']} mm): gaps or several stacks in one series",
            row=row,
            value_a=row["slice_spacing_spread_mm"],
            value_b=row["voxel_z_mm"],
        )
    issue_kinds = {
        "spacing": "nifti_vs_sidecar",
        "dimensions": "nifti_vs_sidecar",
        "qform_sform": "qform_sform_mismatch",
    }
    for row in _each(rows(images, col(images, "header_issues") != "")):
        for issue in str(row["header_issues"]).split(" | "):
            head, _, detail = issue.partition(": ")
            if head in issue_kinds:
                # ReconMatrixPE is not always the stored matrix: Philips exports and
                # resampled or cropped images differ legitimately. A note, not an error.
                severity: Severity = "info" if head == "dimensions" else "error"
                if head == "dimensions":
                    detail += " (may differ legitimately: Philips, resampled or cropped data)"
                out.add(severity, issue_kinds[head], detail, row=row, value_a=head, value_b=detail)


def _check_duplicates(frame: pd.DataFrame, images: pd.DataFrame, out: _Collector) -> None:
    """Series stored twice (one acquisition, several UIDs) and repeated acquisitions.

    Three kinds of finding:

    - ``duplicate_series``: one acquisition stored more than once. Files sharing a
      SeriesInstanceUID (NIfTI copies), and DICOM series of one session with the
      same SeriesNumber and AcquisitionTime (and plane and matrix) under different
      SeriesInstanceUIDs, often in parallel studies and sometimes renamed. One
      finding per acquisition, localizers included.
    - ``repeated_series``: different acquisitions (other SeriesNumber or
      AcquisitionTime) with the same sequence, plane, position and geometry in one
      session: a repeat or rescan, not a copy.
    - ``duplicate_series`` (info): such a group where series number or acquisition
      time is not recorded, so a copy and a repeat cannot be told apart.
    """
    with_uid = rows(
        images, (col(images, "series_uid") != "") & (col(images, "input_kind") != "dicom")
    )
    seen_paths: set[str] = set()
    for uid, group in with_uid.groupby("series_uid"):
        if len(group) < 2:
            continue
        seen_paths.update(map(str, group["path"]))
        first = group.iloc[0]
        out.add(
            "warning",
            "duplicate_series",
            f"stored {len(group)} times: {len(group)} files carry the same SeriesInstanceUID: "
            + ", ".join(Path(str(p)).name for p in group["path"]),
            subject=first["subject_id"],
            session=first["session_id"],
            series=first["series_description"] or Path(str(first["path"])).name,
            path=" ; ".join(map(str, group["path"])),
            value_a=len(group),
            value_b=uid,
        )
    # One acquisition per (subject, session, series number, acquisition time, plane, matrix).
    timed = rows(
        frame,
        (col(frame, "object_kind") == "image")
        & cast("pd.Series", pd.to_numeric(col(frame, "series_number"), errors="coerce")).notna()
        & (col(frame, "acquisition_time").astype(str) != "")
        & ~col(frame, "path").astype(str).isin(seen_paths),
    ).copy()
    acquisition: dict[object, str] = {}
    copy_keys = ["subject_id", "session_id", "series_number", "acquisition_time", "plane", "matrix"]
    for key, group in timed.groupby(copy_keys, dropna=False):
        label = "|".join(str(part) for part in cast("tuple[object, ...]", key))
        for position in group.index:
            acquisition[position] = label
        if len(group) < 2 or col(group, "series_uid").nunique() < 2:
            continue
        slices = cast("pd.Series", pd.to_numeric(col(group, "n_slices"), errors="coerce"))
        if slices.notna().all() and float(slices.max()) > 1.05 * float(slices.min()) + 1:
            continue
        first = group.iloc[0]
        names = [
            str(d) or Path(str(p)).name
            for d, p in zip(group["series_description"], group["path"], strict=True)
        ]
        studies = col(group, "study_uid").astype(str)
        n_studies = len({uid for uid in studies if uid})
        renamed = len(set(names)) > 1
        out.add(
            "warning",
            "duplicate_series",
            f"stored {len(group)} times: series #{_series_number(first['series_number'])} acquired "
            f"{first['acquisition_time']} appears under {len(group)} SeriesInstanceUIDs"
            + (f" in {n_studies} studies (StudyInstanceUID)" if n_studies > 1 else "")
            + ": "
            + ", ".join(names)
            + ("; the copies carry different descriptions" if renamed else "")
            + ". One acquisition: count it once.",
            subject=first["subject_id"],
            session=first["session_id"],
            series=first["series_description"] or Path(str(first["path"])).name,
            path=" ; ".join(map(str, group["path"])),
            value_a=len(group),
            value_b=f"#{_series_number(first['series_number'])} {first['acquisition_time']}",
        )
    keyed = rows(images, ~col(images, "path").astype(str).isin(seen_paths)).copy()
    for column in ("voxel_x_mm", "voxel_y_mm", "voxel_z_mm"):
        keyed[f"_{column}"] = col(keyed, column).astype(float).round(1)
    keys = [
        "subject_id",
        "session_id",
        "sequence",
        "contrast",
        "plane",
        "is_derived",
        "matrix",
        "_voxel_x_mm",
        "_voxel_y_mm",
        "_voxel_z_mm",
    ]
    for _, group in keyed.groupby(keys, dropna=False):
        if len(group) < 2:
            continue
        slices = cast("pd.Series", pd.to_numeric(col(group, "n_slices"), errors="coerce"))
        if slices.notna().all() and float(slices.max()) > 1.05 * float(slices.min()):
            continue
        # Same protocol at another station (cervical and lumbar stacks) is not a copy.
        centers = col(group, "center_mm").astype(str)
        if (centers == "").any():
            continue
        points = pd.DataFrame(
            [[float(value) for value in text.split(";")] for text in centers], index=group.index
        )
        if float((points.max() - points.min()).abs().max()) > DUPLICATE_CENTER_MM:
            continue
        first = group.iloc[0]
        labels = [acquisition.get(position) for position in group.index]
        listed = ", ".join(
            str(d) or Path(str(p)).name
            for d, p in zip(group["series_description"], group["path"], strict=True)
        )
        if all(labels):
            if len(set(labels)) < 2:
                continue  # copies of one acquisition, reported above
            numbers = ", ".join(
                f"#{_series_number(n)} at {t}"
                for n, t in zip(group["series_number"], group["acquisition_time"], strict=True)
            )
            out.add(
                "info",
                "repeated_series",
                f"{len(set(labels))} acquisitions with the same sequence, plane, position and "
                f"geometry in one session ({numbers}): a repeat or rescan, not a stored copy: "
                + listed,
                subject=first["subject_id"],
                session=first["session_id"],
                series=first["series_description"] or Path(str(first["path"])).name,
                path=" ; ".join(map(str, group["path"])),
                value_a=len(set(labels)),
                value_b=f"{first['sequence']} {first['plane']}",
            )
            continue
        same_name = col(group, "series_description").nunique() == 1
        studies = col(group, "study_uid")
        in_studies = bool((studies != "").all()) and studies.nunique() == len(group)
        out.add(
            "warning" if same_name else "info",
            "duplicate_series",
            f"{len(group)} series with the same sequence, plane, position and geometry in one "
            "session"
            + (
                ", each in a different study (StudyInstanceUID) on the same day: probably one "
                "acquisition stored twice"
                if in_studies
                else ""
            )
            + ("" if same_name else " (different descriptions: possibly a repeat)")
            + "; series number or acquisition time is not recorded, so a stored copy and a "
            "repeat cannot be told apart: " + listed,
            subject=first["subject_id"],
            session=first["session_id"],
            series=first["series_description"] or Path(str(first["path"])).name,
            path=" ; ".join(map(str, group["path"])),
            value_a=len(group),
            value_b=f"{first['sequence']} {first['plane']}",
        )


def _grid(row: Row) -> tuple[str, float, float, float, float] | None:
    """Matrix, slice count and voxel sizes of a row, or None when one is unknown."""
    numbers = [
        cast("float", pd.to_numeric(row[key], errors="coerce"))
        for key in ("n_slices", "voxel_x_mm", "voxel_y_mm", "voxel_z_mm")
    ]
    matrix = str(row["matrix"] or "")
    if not matrix or matrix == "nan" or any(math.isnan(n) for n in numbers):
        return None
    slices, x, y, z = numbers
    return matrix, slices, x, y, z


def _center(row: Row) -> tuple[float, ...] | None:
    text = str(row["center_mm"] or "")
    try:
        point = tuple(float(part) for part in text.split(";"))
    except ValueError:
        return None
    return point if len(point) == 3 else None


def _grid_text(row: Row) -> str:
    voxel = "x".join(f"{float(row[k]):g}" for k in ("voxel_x_mm", "voxel_y_mm", "voxel_z_mm"))
    return f"{row['matrix']}x{int(float(row['n_slices']))} at {voxel} mm, centre {row['center_mm']}"


def _same_grid(mask: Row, image: Row) -> bool:
    a, b = _grid(mask), _grid(image)
    if a is None or b is None or a[0] != b[0] or abs(a[1] - b[1]) > 0.5:
        return False
    pairs = zip(a[2:], b[2:], strict=True)
    if any(not math.isclose(x, y, rel_tol=1e-3, abs_tol=1e-3) for x, y in pairs):
        return False
    if str(mask["plane_nearest"]) != str(image["plane_nearest"]):
        return False
    first, second = _center(mask), _center(image)
    return (
        first is not None
        and second is not None
        and max(abs(x - y) for x, y in zip(first, second, strict=True)) <= MASK_CENTER_TOLERANCE_MM
    )


def _check_mask_grids(frame: pd.DataFrame, out: _Collector) -> None:
    """A NIfTI mask whose grid matches no image of its session.

    A mask is drawn on one image: it shares that image's matrix, slice count,
    voxel size, orientation and position. A mask that matches none of the
    session's images (another origin, spacing or shape) does not overlay any
    of them voxel by voxel. Only header geometry is compared: a mask on the
    right grid can still be misplaced in content (``qc_segmentation`` of the
    medmcp-tptbox stack checks that). DICOM masks (SEG objects store only the
    frames that hold a segment) are skipped.
    """
    volumes = rows(frame, col(frame, "input_kind").astype(str) != "dicom")
    for _, group in volumes.groupby(["subject_id", "session_id"], dropna=False):
        kind = col(group, "object_kind").astype(str)
        images = [r for r in _each(rows(group, kind == "image")) if _grid(r) and _center(r)]
        if not images:
            continue
        for mask in _each(rows(group, kind == "mask")):
            if _grid(mask) is None or _center(mask) is None:
                continue
            if any(_same_grid(mask, image) for image in images):
                continue
            nearest = min(
                images,
                key=lambda image: max(
                    abs(x - y)
                    for x, y in zip(
                        cast("tuple[float, ...]", _center(mask)),
                        cast("tuple[float, ...]", _center(image)),
                        strict=True,
                    )
                ),
            )
            out.add(
                "warning",
                "mask_grid_mismatch",
                "mask grid matches no image of its session (matrix, slices, voxel size, "
                f"orientation and centre); nearest is {Path(str(nearest['path'])).name}",
                row=mask,
                value_a=_grid_text(mask),
                value_b=_grid_text(nearest),
            )


def _check_row_notes(frame: pd.DataFrame, out: _Collector) -> None:
    """Findings for damage and header faults the index noted on a row (see :data:`_ROW_NOTES`)."""
    noted = rows(frame, col(frame, "problems") != "")
    for row in _each(noted):
        text = str(row["problems"])
        for pattern, severity, kind in _ROW_NOTES:
            matches = [match.group(0).strip() for match in pattern.finditer(text)]
            if matches:
                out.add(severity, kind, "; ".join(matches), row=row, value_a=kind)


def _check_deep(frame: pd.DataFrame, out: _Collector) -> None:
    """Findings of the full-read check (:mod:`medmcp_cohort.engine.deep_check`)."""
    from medmcp_cohort.engine.deep_check import deep_check

    by_path = {str(row["path"]): row for row in _each(frame)}
    for finding in deep_check(frame):
        row = by_path.get(finding.path)
        severity: Severity = "error" if finding.kind == "damaged_file" else "warning"
        out.add(
            severity,
            finding.kind,
            f"{finding.what} (deep check)",
            row=row,
            path=finding.path,
            value_a=finding.kind,
            value_b=finding.value,
        )


def _series_number(value: object) -> str:
    """A SeriesNumber for a message: ``3``, ``3.5``, or ``?`` when missing."""
    try:
        number = float(str(value))
    except ValueError:
        return "?"
    return "?" if math.isnan(number) else f"{number:g}"


def _check_files(frame: pd.DataFrame, problems: pd.DataFrame | None, out: _Collector) -> None:
    lacking = (col(frame, "object_kind") == "image") & col(frame, "problems").str.contains(
        "no JSON sidecar"
    )
    for row in _each(rows(frame, lacking)):
        out.add(
            "info",
            "image_without_sidecar",
            "BIDS image without a JSON sidecar: no dates, description or parameters",
            row=row,
        )
    if problems is None or problems.empty:
        return
    kinds: dict[str, tuple[Severity, str, str]] = {
        "sidecar_without_image": (
            "info",
            "sidecar_without_image",
            "JSON sidecar without an image next to it",
        ),
        "session_without_images": ("info", "empty_folder", "session folder without any image"),
        "empty_folder": ("info", "empty_folder", "empty folder"),
        "archive_not_indexed": (
            "warning",
            "archive_not_indexed",
            "archive not opened: images inside it are not indexed; extract it first",
        ),
        "no_images": ("warning", "no_images", "the folder holds only tables, no images"),
        "empty_file": ("warning", "empty_file", "zero-byte file without extension"),
        "unrecognised_file": (
            "info",
            "unrecognised_file",
            "file without extension next to DICOM files that is not DICOM",
        ),
        "symlink_loop": ("warning", "symlink_loop", "folder symlink loop, not followed"),
        "unsupported_image_format": (
            "info",
            "unsupported_image_format",
            "image format not read by this stack; not indexed",
        ),
        "symlink_not_followed": (
            "info",
            "symlink_not_followed",
            "folder symlink, not followed",
        ),
        "mask_slice_stack": (
            "info",
            "mask_slice_stack",
            "mask stored as a stack of 2D pictures (PNG ...); not indexed as a series",
        ),
    }
    records = problems.to_dict("records")
    # An empty session folder is reported once, not again for its empty subfolders.
    sessions = [str(r["path"]) for r in records if r["kind"] == "session_without_images"]
    for record in records:
        inside = any(str(record["path"]).startswith(folder + "/") for folder in sessions)
        if record["kind"] == "empty_folder" and inside:
            continue
        mapped = kinds.get(str(record["kind"]))
        if mapped is not None:
            # Archives next to indexed images (a raw download kept beside the
            # extracted data) are worth a note, not a warning.
            severity: Severity = (
                "info" if mapped[1] == "archive_not_indexed" and len(frame) else mapped[0]
            )
            out.add(
                severity,
                mapped[1],
                mapped[2],
                path=record["path"],
                series=Path(str(record["path"])).name,
            )


def check_index(
    frame: pd.DataFrame,
    *,
    problems: pd.DataFrame | None = None,
    dataset_dir: Path | None = None,
    pixels: pd.DataFrame | None = None,
    deep_check: bool = False,
    pixel_hints: pd.DataFrame | None = None,
) -> CheckResult:
    """Run every discrepancy rule over a series index.

    Args:
        frame: The index from ``load_index`` (optionally filtered to a collection).
        problems: The index's ``index_problems.csv`` (files without images, empty
            folders), or None.
        dataset_dir: The indexed folder, used to compare folder names with
            patient ids.
        pixels: ``pixel_regions.csv`` from ``identify_body_regions``, or None.
        pixel_hints: ``pixel_hints.csv`` from ``pixel_second_opinion``, or None;
            its hints become ``pixel_hint`` findings (info), never labels.
        deep_check: Also read every NIfTI file to the end (bad gzip CRC, damaged
            streams, NaN or infinite voxels); slow on large datasets. See
            :mod:`medmcp_cohort.engine.deep_check`.

    Returns:
        A :class:`CheckResult` with one row per finding.
    """
    out = _Collector()
    notes: list[str] = []
    images = _images(frame)
    _check_sequence_names(images, out)
    _check_plane_names(images, out)
    _check_contrast_names(images, out)
    _check_body_part(images, out)
    _check_pixel_regions(images, pixels, out)
    _check_pixel_hints(images, pixel_hints, out)
    _check_subject_ids(frame, dataset_dir, out)
    _check_shared_ids(frame, out)
    _check_dates(frame, out)
    _check_same_date_studies(frame, out)
    _check_protocol(images, out, notes)
    _check_missing_sequences(images, out)
    _check_series_integrity(images, out)
    _check_duplicates(frame, images, out)
    _check_mask_grids(frame, out)
    _check_files(frame, problems, out)
    _check_row_notes(frame, out)
    if deep_check:
        _check_deep(frame, out)
    findings = pd.DataFrame(out.records, columns=pd.Index(FINDING_COLUMNS))
    if len(findings):
        findings["_order"] = col(findings, "severity").map(SEVERITY_ORDER)
        findings = findings.sort_values(
            ["_order", "kind", "subject_id", "session_id"], kind="stable"
        ).drop(columns="_order")
    return CheckResult(findings.reset_index(drop=True), notes, len(frame))
