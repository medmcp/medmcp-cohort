"""Nested (non-BIDS) NIfTI variants and longitudinal variants."""

from __future__ import annotations

from collections.abc import Callable

from tests.layouts.builders import FLAIR, T1, T1_CE, Tree, meta_image, nrrd_image
from tests.layouts.corpus_bids import FLAIR as FLAIR_SIDECAR
from tests.layouts.corpus_bids import bids_visit, description
from tests.layouts.evaluate import Variant

NESTED = "Nested NIfTI"
LONGITUDINAL = "Longitudinal"

_RAW: dict[str, object] = {"is_derived": False, "object_kind": "image"}
_MASK: dict[str, object] = {"object_kind": "mask", "sequence": "segmentation"}


def nifti_visit(
    t: Tree,
    path: Callable[[str], str],
    *,
    person: str,
    visit: str,
    date: str = "",
    order: int = 1,
    sequences: tuple[str, ...] = ("T1", "FLAIR", "T2"),
) -> None:
    """One visit's images; *path* maps a sequence name to the file path."""
    for sequence in sequences:
        t.nifti(
            path(sequence),
            person=person,
            visit=visit,
            date=date,
            order=order,
            labels={**_RAW, "sequence": sequence, "plane": "axial"},
            zooms=(1.0, 1.0, 3.0),
        )


def timeline(
    t: Tree,
    labels: list[str],
    *,
    dates: list[str] | None = None,
    people: tuple[str, ...] = ("P001",),
    template: str = "{person}/{visit}/{sequence}.nii.gz",
    sequences: tuple[str, ...] = ("T1", "FLAIR"),
) -> None:
    """Visits named *labels* (in true order) for each person."""
    for person in people:
        for order, label in enumerate(labels, start=1):
            nifti_visit(
                t,
                lambda s, p=person, v=label: template.format(person=p, visit=v, sequence=s),
                person=person,
                visit=label,
                date="" if dates is None else dates[order - 1],
                order=order,
                sequences=sequences,
            )


# --------------------------------------------------------------------------- #
# Nested NIfTI
# --------------------------------------------------------------------------- #


def coded_subjects(t: Tree) -> None:
    """Study-code subject folders (MSB-0231/V1/T1.nii.gz)."""
    timeline(t, ["V1", "V2"], people=("MSB-0231", "MSB-0232"))


def subject_visit_sequence(t: Tree) -> None:
    """P001/visit1/T1.nii.gz."""
    timeline(t, ["visit1", "visit2"], people=("P001", "P002"))


def flat_visit_word(t: Tree) -> None:
    """P001_visit1_T1.nii.gz, all in one folder."""
    timeline(
        t,
        ["visit1", "visit2"],
        people=("P001", "P002"),
        template="{person}_{visit}_{sequence}.nii.gz",
    )


def flat_v_number(t: Tree) -> None:
    """P001_V1_T1.nii.gz, all in one folder."""
    timeline(
        t, ["V1", "V2"], people=("P001", "P002"), template="{person}_{visit}_{sequence}.nii.gz"
    )


def week_folders(t: Tree) -> None:
    """week-000 / week-012 / week-104."""
    timeline(t, ["week-000", "week-012", "week-104"])


def month_folders(t: Tree) -> None:
    """M00 / M06 / M12 / M24."""
    timeline(t, ["M00", "M06", "M12", "M24"])


def baseline_followup(t: Tree) -> None:
    """Visits baseline / followup1 / followup2."""
    timeline(t, ["baseline", "followup1", "followup2"])


def mixed_formats(t: Tree) -> None:
    """.nii, .nii.gz, .mha and .nrrd in one visit."""
    t.nifti("P001/visit1/T1.nii", person="P001", visit="visit1", labels={**_RAW, "sequence": "T1"})
    t.nifti(
        "P001/visit1/FLAIR.nii.gz",
        person="P001",
        visit="visit1",
        labels={**_RAW, "sequence": "FLAIR"},
    )
    for rel, content, sequence in (
        ("P001/visit1/T2.mha", meta_image(), "T2"),
        ("P001/visit1/PD.nrrd", nrrd_image(), "PD"),
    ):
        t.raw(rel, content)
        t.record_file(rel, person="P001", visit="visit1", labels={**_RAW, "sequence": sequence})


def masks_next_to_images(t: Tree) -> None:
    """Lesion masks and segmentations beside the images and in masks/."""
    nifti_visit(t, lambda s: f"P001/visit1/{s}.nii.gz", person="P001", visit="visit1")
    for name in (
        "FLAIR_lesion_mask.nii.gz",
        "lesion_seg.nii.gz",
        "T1_label.nii.gz",
        "masks/brainmask.nii.gz",
        "tumor_segmentation.nii.gz",
    ):
        t.nifti(f"P001/visit1/{name}", person="P001", visit="visit1", labels=_MASK)


def processed_copies(t: Tree) -> None:
    """T1_brain, T1_reg, FLAIR_n4, FLAIR_bet, T1_MNI next to the originals."""
    nifti_visit(t, lambda s: f"P001/visit1/{s}.nii.gz", person="P001", visit="visit1")
    for name, sequence in (
        ("T1_brain", "T1"),
        ("T1_reg", "T1"),
        ("FLAIR_n4", "FLAIR"),
        ("FLAIR_bet", "FLAIR"),
        ("T1_MNI", "T1"),
        ("FLAIR_to_T1_warped", "FLAIR"),
    ):
        t.nifti(
            f"P001/visit1/{name}.nii.gz",
            person="P001",
            visit="visit1",
            labels={"is_derived": True, "sequence": sequence},
        )


def dcm2niix_names(t: Tree) -> None:
    """dcm2niix default names with sidecars under patient/date folders."""
    for person, day in (("P001", "20230301"), ("P002", "20230305")):
        for name, sidecar, sequence in (
            ("T1_MPRAGE_SAG_3", {"SeriesDescription": "T1_MPRAGE_SAG", "SeriesNumber": 3}, "T1"),
            ("t2_tirm_tra_dark-fluid_4", {**FLAIR_SIDECAR, "SeriesNumber": 4}, "FLAIR"),
        ):
            t.nifti(
                f"{person}/{day}/{name}.nii.gz",
                person=person,
                visit=day,
                date=f"{day[:4]}-{day[4:6]}-{day[6:]}",
                labels={**_RAW, "sequence": sequence},
                sidecar={
                    **sidecar,
                    "AcquisitionDateTime": f"{day[:4]}-{day[4:6]}-{day[6:]}T08:00:00",
                },
            )


# --------------------------------------------------------------------------- #
# Longitudinal
# --------------------------------------------------------------------------- #

_DATES = ["2021-01-15", "2021-07-20", "2022-01-18"]


def _date_folders(
    fmt: Callable[[str], str], people: tuple[str, ...] = ("P001", "P002")
) -> Callable[[Tree], None]:
    def build(t: Tree) -> None:
        labels = [fmt(day) for day in _DATES]
        for person in people:
            for order, (label, day) in enumerate(zip(labels, _DATES, strict=True), start=1):
                nifti_visit(
                    t,
                    lambda s, p=person, v=label: f"{p}/{v}/{s}.nii.gz",
                    person=person,
                    visit=label,
                    date=day,
                    order=order,
                    sequences=("T1", "FLAIR"),
                )

    return build


def _german(day: str) -> str:
    return f"{day[8:]}.{day[5:7]}.{day[:4]}"


def relative_days(t: Tree) -> None:
    """day0 / day7 / day30 / day180."""
    timeline(t, ["day0", "day7", "day30", "day180"])


def relative_weeks(t: Tree) -> None:
    """week2 / week12 / week52 (unpadded numbers)."""
    timeline(t, ["week2", "week12", "week52"])


def relative_months(t: Tree) -> None:
    """month3 / month12 / month24 written out."""
    timeline(t, ["month3", "month12", "month24"])


def table_dates(t: Tree) -> None:
    """Visits V1/V2 undated in the images; the dates are in a clinical table."""
    timeline(
        t, ["V1", "V2"], people=("P001", "P002"), template="{person}/{visit}/{sequence}.nii.gz"
    )
    t.text(
        "clinical/visits.csv",
        "patient_id,visit,scan_date,edss\nP001,V1,2021-01-15,2.0\nP001,V2,2021-07-20,2.5\n"
        "P002,V1,2021-02-01,1.0\nP002,V2,2021-08-03,1.5\n",
    )


def _shifted(dates: dict[str, list[str]]) -> Callable[[Tree], None]:
    def build(t: Tree) -> None:
        for person, days in dates.items():
            for order, day in enumerate(days, start=1):
                t.dicom_series(
                    f"{person}/{day}/T1",
                    key=f"{person} {day}",
                    person=person,
                    visit=day,
                    date=day,
                    order=order,
                    preset=T1,
                    study_key=day,
                    tags={"PatientAge": f"{40 + order:03d}Y"},
                )

    return build


def same_day_repeat(t: Tree) -> None:
    """One study with the T1 repeated (motion), and a second same-day study (its own exam)."""
    for number, key in ((3, "T1 first"), (7, "T1 repeat")):
        t.dicom_series(
            f"P001/study1/SE{number}",
            key=key,
            person="P001",
            visit="v1",
            date="2023-05-02",
            preset=T1,
            series_number=number,
        )
    t.dicom_series(
        "P001/study2/SE1",
        key="FLAIR control",
        person="P001",
        visit="v2",
        date="2023-05-02",
        order=2,
        preset=FLAIR,
        study_key="control",
        study_description="MRT Schaedel Kontrolle",
        study_time="150000",
    )


def same_day_bids(t: Tree) -> None:
    """Two BIDS sessions acquired on the same date (repeat scan)."""
    description(t)
    bids_visit(t, "sub-01", "ses-01", date="2022-03-03", sidecar_date="2022-03-03T08:00:00")
    bids_visit(
        t, "sub-01", "ses-02", date="2022-03-03", order=2, sidecar_date="2022-03-03T15:00:00"
    )


def missing_middle(t: Tree) -> None:
    """week-000 and week-024; the week-012 folder exists but is empty."""
    timeline(t, ["week-000", "week-024"])
    (t.root / "P001" / "week-012").mkdir(parents=True)


def pre_post(t: Tree) -> None:
    """BIDS ses-pre / ses-post, undated."""
    description(t)
    bids_visit(t, "sub-01", "ses-pre")
    bids_visit(t, "sub-01", "ses-post", order=2)


def dicom_years(t: Tree) -> None:
    """Three DICOM visits over two years; age and sex consistent."""
    _shifted({"P001": ["2019-02-01", "2020-02-03", "2021-02-01"]})(t)
    t.dicom_series(
        "P001/2021-02-01/T1KM",
        key="P001 T1 KM",
        person="P001",
        visit="2021-02-01",
        date="2021-02-01",
        order=3,
        preset=T1_CE,
        series_number=2,
        study_key="2021-02-01",
        tags={"PatientAge": "043Y"},
    )


VARIANTS: list[Variant] = [
    Variant(
        "nifti_subject_visit_sequence",
        NESTED,
        "subject/visit/sequence.nii.gz",
        subject_visit_sequence,
        order=True,
    ),
    Variant(
        "nifti_coded_subjects",
        NESTED,
        "study-code subject folders MSB-0231/V1/",
        coded_subjects,
        order=True,
    ),
    Variant(
        "nifti_flat_visit_word",
        NESTED,
        "flat subject_visit1_sequence.nii.gz",
        flat_visit_word,
        order=True,
    ),
    Variant(
        "nifti_flat_v_number", NESTED, "flat subject_V1_sequence.nii.gz", flat_v_number, order=True
    ),
    Variant(
        "nifti_week_folders",
        NESTED,
        "visits week-000 / week-012 / week-104",
        week_folders,
        order=True,
    ),
    Variant(
        "nifti_month_folders", NESTED, "visits M00 / M06 / M12 / M24", month_folders, order=True
    ),
    Variant(
        "nifti_baseline_followup",
        NESTED,
        "visits baseline / followup1 / followup2",
        baseline_followup,
        order=True,
    ),
    Variant("nifti_mixed_formats", NESTED, ".nii / .nii.gz / .mha / .nrrd", mixed_formats),
    Variant("nifti_masks", NESTED, "masks and segmentations next to images", masks_next_to_images),
    Variant(
        "nifti_processed_copies",
        NESTED,
        "_brain / _reg / _n4 / _bet / _MNI copies",
        processed_copies,
    ),
    Variant(
        "nifti_dcm2niix_names",
        NESTED,
        "dcm2niix names + sidecars under patient/date",
        dcm2niix_names,
    ),
    Variant(
        "long_dates_iso",
        LONGITUDINAL,
        "visit folders YYYY-MM-DD",
        _date_folders(lambda d: d),
        order=True,
    ),
    Variant(
        "long_dates_compact",
        LONGITUDINAL,
        "visit folders YYYYMMDD",
        _date_folders(lambda d: d.replace("-", "")),
        order=True,
    ),
    Variant(
        "long_dates_german",
        LONGITUDINAL,
        "visit folders DD.MM.YYYY",
        _date_folders(_german),
        order=True,
    ),
    Variant(
        "long_dates_german_coded_subjects",
        LONGITUDINAL,
        "visit folders DD.MM.YYYY under study codes (MSB-0231)",
        _date_folders(_german, people=("MSB-0231", "MSB-0232")),
        order=True,
    ),
    Variant(
        "long_dates_underscore",
        LONGITUDINAL,
        "visit folders YYYY_MM_DD",
        _date_folders(lambda d: d.replace("-", "_")),
        order=True,
    ),
    Variant(
        "long_dates_with_text",
        LONGITUDINAL,
        "visit folders '2021-01-15 MRT Kopf'",
        _date_folders(lambda d: f"{d} MRT Kopf"),
        order=True,
    ),
    Variant(
        "long_dates_ses_prefix",
        LONGITUDINAL,
        "visit folders ses-2021-01-15",
        _date_folders(lambda d: f"ses-{d}"),
        order=True,
    ),
    Variant(
        "long_relative_days",
        LONGITUDINAL,
        "day0 / day7 / day30 / day180",
        relative_days,
        order=True,
    ),
    Variant(
        "long_relative_weeks", LONGITUDINAL, "week2 / week12 / week52", relative_weeks, order=True
    ),
    Variant(
        "long_relative_months",
        LONGITUDINAL,
        "month3 / month12 / month24",
        relative_months,
        order=True,
    ),
    Variant(
        "long_table_dates",
        LONGITUDINAL,
        "dates only in a clinical table",
        table_dates,
        order=True,
        table_named="visits.csv",
    ),
    Variant(
        "long_shifted_future",
        LONGITUDINAL,
        "anonymiser-shifted dates in the 2160s",
        _shifted({"P001": ["2161-03-02", "2161-09-14"], "P002": ["2158-01-05", "2159-01-05"]}),
        order=True,
    ),
    Variant(
        "long_shifted_early",
        LONGITUDINAL,
        "anonymiser-shifted dates in the 1910s",
        _shifted({"P001": ["1912-05-01", "1912-11-01"], "P002": ["1921-03-03", "1922-03-03"]}),
        order=True,
        findings_absent=frozenset({"placeholder_date"}),
    ),
    Variant(
        "long_same_day_repeat",
        LONGITUDINAL,
        "same-day repeat series and a same-day control study",
        same_day_repeat,
        select=(({"sequence": ["T1"]}, 2),),
    ),
    Variant(
        "long_same_day_bids",
        LONGITUDINAL,
        "two BIDS sessions on one date",
        same_day_bids,
        order=True,
        findings_present=frozenset({"same_date_sessions"}),
    ),
    Variant(
        "long_missing_middle",
        LONGITUDINAL,
        "missing middle timepoint (empty week-012 folder)",
        missing_middle,
        order=True,
        findings_present=frozenset({"empty_folder"}),
    ),
    Variant("long_pre_post", LONGITUDINAL, "BIDS ses-pre / ses-post undated", pre_post, order=True),
    Variant(
        "long_dicom_years",
        LONGITUDINAL,
        "three DICOM visits over two years",
        dicom_years,
        order=True,
        findings_absent=frozenset({"age_backwards", "sex_differs", "subject_id_vs_header"}),
    ),
]
