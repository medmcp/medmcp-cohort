"""Index follow-ups: label-timed sessions, MPR acquisitions, EPI time series, blank IDs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from medmcp_cohort.engine.dataset_index import (
    build_series_index,
    col,
    mpr_is_acquisition,
    session_label_time,
)
from medmcp_cohort.engine.dataset_query import load_index, summarize_index
from medmcp_cohort.engine.series_rules import AcquisitionParams, classify_sequence, header_class
from tests.dataset_fixtures import where, write_nifti, write_series

# --------------------------------------------------------------------------- #
# Session labels with a time but no date
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("label", "unit", "amount", "repeat"),
    [
        ("week-012", "week", 12.0, 0),
        ("week-000-2", "week", 0.0, 2),
        ("ses-week-4", "week", 4.0, 0),
        ("day-30", "day", 30.0, 0),
        ("month-06", "month", 6.0, 0),
        ("M06", "month", 6.0, 0),
        ("6months", "month", 6.0, 0),
        ("year-1", "year", 1.0, 0),
        ("baseline", "", 0.0, 0),
        ("followup2", "", None, 0),
        ("fu-3", "", None, 0),
    ],
)
def test_session_label_times(label: str, unit: str, amount: float | None, repeat: int) -> None:
    """Week, day, month and year offsets and baseline / follow-up orders are read."""
    found = session_label_time(label)
    assert found is not None
    assert (found.unit, found.amount, found.repeat) == (unit, amount, repeat)


@pytest.mark.parametrize("label", ["ses-01", "2020-01-01", "tp1", "prediction", "w2", "T1"])
def test_labels_without_a_time(label: str) -> None:
    """Plain numbers, dates and words name no label time."""
    assert session_label_time(label) is None


@pytest.mark.parametrize(
    "labels",
    [
        ["screening", "ses-pre", "intra", "ses-post", "followup1", "fu-2"],
        ["preop", "post-op"],
        ["pre_treatment", "posttreatment", "followup"],
    ],
)
def test_treatment_phases_order_undated_sessions(labels: list[str]) -> None:
    """Order is screening, pre, intra, post, then numbered follow-ups; no dates needed."""
    times = [session_label_time(label) for label in labels]
    assert all(time is not None and time.amount is None for time in times)
    orders = [time.order for time in times if time is not None]
    assert orders == sorted(orders) and len(set(orders)) == len(orders)


def _lumiere_like(root: Path, weeks: dict[str, list[str]]) -> Path:
    for patient, labels in weeks.items():
        for label in labels:
            for sequence in ("T1", "FLAIR"):
                write_nifti(root / patient / label / f"{sequence}.nii.gz")
    return root


def test_week_labels_give_ordered_label_derived_intervals(tmp_path: Path) -> None:
    """LUMIERE-style week-NNN timepoints: ordered by week, days = weeks x 7, marked as labels."""
    root = _lumiere_like(
        tmp_path / "lumiere",
        {
            "Patient-001": ["week-000-1", "week-000-2", "week-044", "week-056"],
            "Patient-002": ["week-003", "week-021", "week-100"],
        },
    )
    frame = build_series_index(root).frame
    sessions = frame.drop_duplicates(["subject_id", "session_id"])
    p2 = where(sessions, "subject_id", "Patient-002")
    assert list(p2["session_id"]) == ["week-003", "week-021", "week-100"]
    assert list(p2["days_since_first_session"]) == [0, 126, 679]
    assert set(sessions["days_basis"]) == {"label_weeks"}
    assert set(sessions["session_date"]) == {""}

    frame.to_csv(tmp_path / "index.csv", index=False)
    facts = summarize_index(load_index(tmp_path / "index.csv")).facts
    assert facts["intervals_available"] is True
    assert facts["interval_basis"] == {"label_weeks": 5}
    assert facts["interval_label_unit"] == "week"
    # Patient-001: 0, 44, 12 weeks; Patient-002: 18, 79 weeks.
    assert facts["interval_in_label_unit_all_consecutive"]["median"] == 18.0
    assert facts["interval_in_label_unit_excluding_zero"]["n"] == 4
    assert facts["n_zero_intervals"] == 1
    assert facts["followup_in_label_unit"] == {
        "n": 2,
        "mean": 76.5,
        "median": 76.5,
        "min": 56.0,
        "max": 97.0,
    }
    assert "DERIVED FROM SESSION LABELS" in facts["interval_note"]
    assert "derived from the labels, not from dates" in facts["dates"]["note"]


def test_month_labels_use_30_44_days_and_order_labels_give_no_days(tmp_path: Path) -> None:
    """Months count 30.44 days; baseline / followupN orders sessions without inventing days."""
    root = tmp_path / "data"
    for label in ("M12", "baseline", "M06"):
        write_nifti(root / "sub01" / label / "T1.nii.gz")
    for label in ("followup2", "baseline", "followup1"):
        write_nifti(root / "sub02" / label / "T1.nii.gz")
    frame = build_series_index(root).frame
    sub01 = where(frame, "subject_id", "sub01")
    assert list(sub01["session_id"]) == ["baseline", "M06", "M12"]
    assert list(sub01["days_since_first_session"]) == [0, 183, 365]
    assert set(sub01["days_basis"]) == {"label_months"}
    sub02 = where(frame, "subject_id", "sub02")
    assert list(sub02["session_id"]) == ["baseline", "followup1", "followup2"]
    assert col(sub02, "days_since_first_session").isna().all()
    assert set(sub02["days_basis"]) == {""}


def test_dated_sessions_keep_date_basis(tmp_path: Path) -> None:
    """A subject with dates is timed by its dates, never by its labels."""
    root = tmp_path / "dicom"
    write_series(root / "a", patient="P1", study_date="20200101", description="T1")
    write_series(root / "b", patient="P1", study_date="20200131", description="T1")
    frame = build_series_index(root).frame
    assert list(frame["days_since_first_session"]) == [0, 30]
    assert set(frame["days_basis"]) == {"date"}


# --------------------------------------------------------------------------- #
# MPR in ImageType
# --------------------------------------------------------------------------- #


def test_mpr_rule() -> None:
    r"""ORIGINAL\PRIMARY\MPR with regular geometry and a plain name is an acquisition."""
    acquisition = ("ORIGINAL", "PRIMARY", "MPR")
    assert mpr_is_acquisition(acquisition, "3D_AX_T1_postcontrast", regular=True)
    assert not mpr_is_acquisition(acquisition, "MPR cor", regular=True)
    assert not mpr_is_acquisition(acquisition, "Reformatted", regular=True)
    assert not mpr_is_acquisition(acquisition, "3D_AX_T1", regular=False)
    assert not mpr_is_acquisition(("DERIVED", "SECONDARY", "MPR"), "T2 COR", regular=True)
    assert not mpr_is_acquisition(("ORIGINAL", "PRIMARY", "MPR", "MIP"), "T1", regular=True)


def test_remind_style_mpr_acquisitions_are_original_and_reformats_stay_derived(
    tmp_path: Path,
) -> None:
    r"""ReMIND's ORIGINAL\PRIMARY\MPR series are kept; 'MPR cor' and DERIVED MPRs are not."""
    root = tmp_path / "dicom"
    common: dict[str, Any] = {"patient": "P1", "study_date": "20200101"}
    write_series(
        root / "acq",
        description="3D_AX_T1_postcontrast",
        ImageType=["ORIGINAL", "PRIMARY", "MPR"],
        **common,
    )
    write_series(
        root / "named", description="T2 MPR cor", ImageType=["ORIGINAL", "PRIMARY", "MPR"], **common
    )
    write_series(
        root / "derived",
        description="T2 SPC COR",
        ImageType=["DERIVED", "SECONDARY", "MPR"],
        **common,
    )
    frame = build_series_index(root).frame
    derived = dict(zip(frame["series_description"], frame["is_derived"], strict=True))
    assert derived == {"3D_AX_T1_postcontrast": False, "T2 MPR cor": True, "T2 SPC COR": True}


def test_nifti_sidecar_mpr_follows_the_same_rule(tmp_path: Path) -> None:
    """vs-bids: a sidecar 'MPR cor' stays derived; a plainly named MPR acquisition does not."""
    anat = tmp_path / "bids" / "sub-01" / "ses-01" / "anat"
    write_nifti(
        anat / "sub-01_ses-01_T2w.nii.gz",
        sidecar={"SeriesDescription": "MPR cor", "ImageType": ["ORIGINAL", "PRIMARY", "MPR"]},
    )
    write_nifti(
        anat / "sub-01_ses-01_T1w.nii.gz",
        sidecar={"SeriesDescription": "3D_AX_T1", "ImageType": ["ORIGINAL", "PRIMARY", "MPR"]},
    )
    frame = build_series_index(tmp_path / "bids").frame
    derived = dict(zip(frame["bids_suffix"], frame["is_derived"], strict=True))
    assert derived == {"T1w": False, "T2w": True}


# --------------------------------------------------------------------------- #
# Sequences from header facts alone
# --------------------------------------------------------------------------- #


def _epi(**values: object) -> AcquisitionParams:
    base: dict[str, object] = {
        "tr_ms": 2000.0,
        "te_ms": 30.0,
        "scanning_sequence": "EP",
        "image_type": ("ORIGINAL", "PRIMARY", "M", "ND", "MOSAIC"),
        "n_volumes": 4,
    }
    base.update(values)
    return AcquisitionParams(**base)  # type: ignore[arg-type]


def test_header_rules() -> None:
    """EPI time series, b-values and field maps are named; anything unclear is not."""
    assert header_class(_epi()) == (
        "bold",
        "EPI time series: 4 volumes, TE=30 TR=2000, no diffusion",
    )
    assert header_class(_epi(scanning_sequence="GR", image_type=("ORIGINAL", "EPI"))) is not None
    # One volume (a distortion reference), long TE (spin echo) or diffusion: not BOLD.
    assert header_class(_epi(n_volumes=1)) is None
    assert header_class(_epi(te_ms=60.0)) is None
    assert header_class(_epi(image_type=("ORIGINAL", "DIFFUSION"))) is None
    assert header_class(_epi(scanning_sequence="GR", image_type=())) is None
    assert header_class(_epi(b_value=1000.0)) == ("DWI", "DiffusionBValue 1000")
    assert header_class(AcquisitionParams(image_type=("ORIGINAL", "FIELDMAPHZ")))[0] == "fieldmap"  # type: ignore[index]


def test_a_name_still_wins_over_the_header() -> None:
    """Header rules only fill in when no name rule matched."""
    named = classify_sequence([("description", "t1_mprage")], modality="MR", params=_epi())
    assert named.label == "T1"
    unnamed = classify_sequence([("description", "ax_asc_35sl")], modality="MR", params=_epi())
    assert (unnamed.label, unnamed.confidence) == ("bold", "low")


def test_mosaic_epi_series_is_bold(tmp_path: Path) -> None:
    """A Siemens mosaic EPI series of several files (volumes) is a BOLD time series."""
    root = tmp_path / "dicom"
    write_series(
        root / "epi",
        patient="P1",
        study_date="20200101",
        description="ax_asc_35sl",
        n=4,
        ScanningSequence="EP",
        RepetitionTime=3000.0,
        EchoTime=30.0,
        ImageType=["ORIGINAL", "PRIMARY", "M", "ND", "MOSAIC"],
    )
    frame = build_series_index(root).frame
    assert frame["sequence"].tolist() == ["bold"]


# --------------------------------------------------------------------------- #
# Blank patient IDs and same-date studies from different scanners
# --------------------------------------------------------------------------- #


def test_blank_patient_id_makes_each_study_its_own_subject(tmp_path: Path) -> None:
    """Without PatientID or PatientName nothing links two studies: two subjects, not one ''."""
    root = tmp_path / "dicom"
    write_series(root / "a", patient="", study_date="20080101", description="T1", study_uid="1.9.1")
    write_series(root / "b", patient="", study_date="20180101", description="T1", study_uid="1.9.2")
    frame = build_series_index(root).frame
    assert sorted(frame["subject_id"]) == ["study-1.9.1", "study-1.9.2"]


def test_same_date_studies_on_different_vendors_are_two_sessions(tmp_path: Path) -> None:
    """dcm_qa 'DEV': a GE and a Siemens study on one date are two visits."""
    root = tmp_path / "dicom"
    common: dict[str, Any] = {"patient": "DEV", "study_date": "20180918"}
    write_series(
        root / "ge",
        description="epi",
        study_uid="1.8.1",
        Manufacturer="GE MEDICAL SYSTEMS",
        **common,
    )
    write_series(
        root / "si", description="epi", study_uid="1.8.2", Manufacturer="SIEMENS", **common
    )
    write_series(
        root / "si2", description="t1", study_uid="1.8.3", Manufacturer="SIEMENS", **common
    )
    frame = build_series_index(root).frame
    per_session = frame.groupby("session_id")["study_uid"].nunique()
    assert sorted(int(n) for n in per_session) == [1, 2]
    assert "different manufacturers (ge, siemens)" in str(frame["problems"].iloc[0])
