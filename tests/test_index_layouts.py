"""Real-world layouts the index must read: synthetic trees mirroring open datasets.

Each test copies the shape of a dataset that broke an earlier version:
openneuro-ds005096 (dates in ``ses-YYYYMMDD``), LUMIERE (nested timepoints with
processed copies), ReMIND (pre- and intra-operative study on one shifted date)
against UPENN-GBM (one visit split into many studies) and dcm_qa_enh (enhanced
multi-frame DICOM).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from pydicom.uid import generate_uid

from medmcp_cohort.engine.dataset_index import build_series_index, col, rows, session_label_date
from medmcp_cohort.tools.dataset import check_dataset, index_dataset, summarize_dataset
from tests.dataset_fixtures import (
    AXIAL,
    by_file_name,
    distinct,
    where,
    write_enhanced,
    write_nifti,
    write_series,
)


def _findings(root: Path, tmp_path: Path) -> pd.DataFrame:
    """Index *root* into a work folder outside it and return check_dataset's findings."""
    out = tmp_path / "work"
    index_dataset(root, out)
    result = check_dataset(out)
    return pd.read_csv(result["discrepancies_path"], keep_default_na=False)


def _kind(findings: pd.DataFrame, kind: str) -> pd.DataFrame:
    return rows(findings, col(findings, "kind") == kind)


# --------------------------------------------------------------------------- #
# Dates in session labels (openneuro-ds005096)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("label", "iso"),
    [
        ("ses-20181104", "2018-11-04"),
        ("20181104", "2018-11-04"),
        ("session_2018-11-04", "2018-11-04"),
        ("visit-19991231", "1999-12-31"),
    ],
)
def test_session_label_dates(label: str, iso: str) -> None:
    """A label that is a date gives that date."""
    parsed, note = session_label_date(label)
    assert parsed is not None and parsed.isoformat() == iso
    assert note == ""


@pytest.mark.parametrize(
    ("label", "reason"),
    [("ses-20181404", "month 14"), ("ses-20180231", "day 31"), ("ses-20181300", "month 13")],
)
def test_impossible_session_label_dates_are_reported(label: str, reason: str) -> None:
    """``ses-20181404`` is not turned into another date; the note says why."""
    parsed, note = session_label_date(label)
    assert parsed is None
    assert reason in note and label in note


@pytest.mark.parametrize("label", ["ses-01", "ses-baseline", "week-044", "ses-2018", "123456789"])
def test_labels_that_are_not_dates(label: str) -> None:
    """Ordinary labels give neither a date nor a note."""
    assert session_label_date(label) == (None, "")


def test_bids_session_dates_from_labels(tmp_path: Path) -> None:
    """Sessions dated only by their label get that date; a sidecar date still wins."""
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({"Name": "TOF"}))
    tof: dict[str, object] = {
        "SeriesDescription": "TOF 3D multi-slab",
        "AcquisitionTime": "15:47:53.78",
    }
    for session in ("ses-20150108", "ses-20160113", "ses-20181404"):
        write_nifti(
            root / "sub-011" / session / "anat" / f"sub-011_{session}_angio.nii.gz", sidecar=tof
        )
    write_nifti(
        root / "sub-012" / "ses-20100904" / "anat" / "sub-012_ses-20100904_angio.nii.gz",
        sidecar={**tof, "AcquisitionDateTime": "2010-09-05T10:00:00"},
    )
    frame = build_series_index(root).frame
    sub11 = where(frame, "subject_id", "sub-011").set_index("session_id")
    assert sub11.loc["ses-20150108", "session_date"] == "2015-01-08"
    assert sub11.loc["ses-20160113", "days_since_first_session"] == 370
    assert sub11.loc["ses-20181404", "session_date"] == ""
    assert "invalid date in session label 'ses-20181404'" in sub11.loc["ses-20181404", "problems"]
    assert where(frame, "subject_id", "sub-012")["session_date"].tolist() == ["2010-09-05"]

    summary = summarize_dataset(Path(index_dataset(root, tmp_path / "work")["index_path"]))
    assert summary["dates"]["sessions_with_date"] == 3
    intervals = cast("dict[str, float]", summary["interval_days_all_consecutive"])
    assert intervals["median"] == 370

    findings = _findings(root, tmp_path)
    invalid = _kind(findings, "invalid_session_date")
    assert invalid[["severity", "subject_id", "session_id"]].values.tolist() == [
        ["warning", "sub-011", "ses-20181404"]
    ]


def test_plain_folders_with_date_named_sessions(tmp_path: Path) -> None:
    """``P1/20200101/T1.nii.gz``: a date folder is a dated session outside BIDS too."""
    root = tmp_path / "raw"
    for day in ("20200101", "20200301"):
        write_nifti(root / "patient01" / day / "T1.nii.gz")
    frame = build_series_index(root).frame
    assert distinct(frame, "session_date") == ["2020-01-01", "2020-03-01"]
    assert sorted(frame["days_since_first_session"].tolist()) == [0, 60]


# --------------------------------------------------------------------------- #
# Nested timepoints with processed copies (LUMIERE)
# --------------------------------------------------------------------------- #


def _lumiere_tree(root: Path) -> Path:
    for patient, weeks in (("Patient-001", ("week-000-1", "week-000-2", "week-044")),):
        for week in weeks:
            point = root / patient / week
            for sequence in ("T1", "CT1", "T2", "FLAIR"):
                write_nifti(point / f"{sequence}.nii.gz")
            glio = point / "HD-GLIO-AUTO-segmentation"
            write_nifti(glio / "registered" / "CT1_r2s_bet_reg.nii.gz")
            write_nifti(glio / "registered" / "T1_r2s_bet.nii.gz")
            write_nifti(glio / "registered" / "segmentation.nii.gz")
            write_nifti(glio / "native" / "segmentation_T1_origspace.nii.gz")
            brats = point / "DeepBraTumIA-segmentation"
            write_nifti(brats / "atlas" / "skull_strip" / "flair_skull_strip.nii.gz")
            write_nifti(brats / "atlas" / "skull_strip" / "brain_mask.nii.gz")
            write_nifti(brats / "native" / "segmentation" / "ct1_seg_mask.nii.gz")
    # Only two sequences at this timepoint, nothing processed.
    write_nifti(root / "Patient-002" / "week-010" / "T1.nii.gz")
    write_nifti(root / "Patient-002" / "week-010" / "CT1.nii.gz")
    return root


def test_nested_timepoints_with_processed_copies(tmp_path: Path) -> None:
    """Subject = patient folder, session = timepoint folder; processed copies are derived."""
    frame = build_series_index(_lumiere_tree(tmp_path / "Imaging")).frame
    assert distinct(frame, "subject_id") == ["Patient-001", "Patient-002"]
    assert distinct(where(frame, "subject_id", "Patient-001"), "session_id") == [
        "week-000-1",
        "week-000-2",
        "week-044",
    ]
    raw = rows(frame, col(frame, "is_derived") == False)  # noqa: E712  # object column
    assert len(raw) == 3 * 4 + 2
    assert sorted({Path(str(path)).name for path in raw["path"]}) == [
        "CT1.nii.gz",
        "FLAIR.nii.gz",
        "T1.nii.gz",
        "T2.nii.gz",
    ]
    ct1 = rows(raw, col(raw, "path").str.endswith("CT1.nii.gz"))
    assert set(ct1["sequence"]) == {"T1"} and set(ct1["contrast"]) == {"yes"}
    assert set(rows(raw, col(raw, "path").str.endswith("/T1.nii.gz"))["contrast"]) == {"unknown"}
    assert set(raw["modality"]) == {"MR"}

    processed = by_file_name(where(frame, "session_id", "week-044"))
    copy = processed.loc["CT1_r2s_bet_reg.nii.gz"]
    assert bool(copy["is_derived"]) and copy["sequence"] == "T1"
    assert "processing folder 'HD-GLIO-AUTO-segmentation/registered'" in copy["problems"]
    masks = where(frame, "object_kind", "mask")
    assert {Path(str(p)).name for p in masks["path"]} == {
        "segmentation.nii.gz",
        "segmentation_T1_origspace.nii.gz",
        "brain_mask.nii.gz",
        "ct1_seg_mask.nii.gz",
    }
    assert set(frame["sequence"]) <= {"T1", "T2", "FLAIR", "segmentation"}


def test_subject_folder_found_above_a_container_folder(tmp_path: Path) -> None:
    """``Patient-003/week-010/nifti/T1.nii.gz``: the container folder is not the subject."""
    root = tmp_path / "raw"
    write_nifti(root / "Patient-003" / "week-010" / "nifti" / "T1.nii.gz")
    write_nifti(root / "Patient-003" / "week-020" / "nifti" / "T1.nii.gz")
    # A T1/T2 folder below a subject still names the sequence, not a timepoint.
    write_nifti(root / "sub7" / "T2" / "image.nii.gz")
    frame = build_series_index(root).frame
    patient = where(frame, "subject_id", "Patient-003")
    assert distinct(patient, "session_id") == ["week-010", "week-020"]
    assert set(patient["sequence"]) == {"T1"}
    other = where(frame, "subject_id", "sub7").iloc[0]
    assert (other["session_id"], other["sequence"]) == ("1", "T2")


def test_processing_words_above_the_subject_do_not_mark_copies(tmp_path: Path) -> None:
    """``MSLesSeg Dataset/train/P6/...`` and ``results/P1/...`` are raw data, not copies."""
    root = tmp_path / "data"
    write_nifti(root / "MSLesSeg Dataset" / "train" / "P6" / "T1" / "P6_T1_FLAIR.nii.gz")
    write_nifti(root / "MSLesSeg_RAW" / "P7" / "T2" / "P7_T2_T1.nii.gz")
    write_nifti(root / "results" / "P1" / "T1.nii.gz")
    frame = build_series_index(root).frame
    assert not col(frame, "is_derived").astype(bool).any()
    assert sorted(str(subject).rsplit("/", 1)[-1] for subject in frame["subject_id"]) == [
        "P1",
        "P6",
        "P7",
    ]


def test_processed_file_name_next_to_the_original_is_derived(tmp_path: Path) -> None:
    """``T1_bet.nii.gz`` beside ``T1.nii.gz`` is a processed copy."""
    root = tmp_path / "raw"
    write_nifti(root / "patient01" / "T1.nii.gz")
    write_nifti(root / "patient01" / "T1_bet.nii.gz")
    frame = by_file_name(build_series_index(root).frame)
    assert not bool(frame.loc["T1.nii.gz", "is_derived"])
    assert bool(frame.loc["T1_bet.nii.gz", "is_derived"])


# --------------------------------------------------------------------------- #
# Several studies on one date (ReMIND vs UPENN-GBM)
# --------------------------------------------------------------------------- #


def _study(root: Path, patient: str, study: str, description: str, times: list[str]) -> str:
    uid = f"1.2.826.{abs(hash((patient, study))) % 10**8}"
    for number, time in enumerate(times, start=1):
        write_series(
            root / patient / study / f"s{number}",
            patient=patient,
            study_date="19821225",
            description=f"3D_AX_T{1 + number % 2}_{study}",
            study_uid=uid,
            StudyDescription=description,
            SeriesTime=time,
            SeriesNumber=number,
        )
    return uid


def test_pre_and_intra_operative_studies_on_one_date_stay_apart(tmp_path: Path) -> None:
    """ReMIND: ``Preop`` and ``Intraop`` on one shifted date are two sessions."""
    root = tmp_path / "remind"
    _study(root, "ReMIND-001", "b", "Intraop", ["171030", "171031", "171032"])
    _study(root, "ReMIND-001", "a", "Preop", ["171026", "171027"])
    # The tumour segmentation of the pre-op study was made later the same day.
    write_series(
        root / "ReMIND-001" / "seg",
        patient="ReMIND-001",
        study_date="19821225",
        description="tumor seg",
        study_uid=f"1.2.826.{abs(hash(('ReMIND-001', 'a'))) % 10**8}",
        StudyDescription="Preop",
        SeriesTime="173243",
        Modality="SEG",
    )
    frame = build_series_index(root).frame
    sessions = frame.drop_duplicates("session_id").set_index("session_id")
    assert list(sessions.index) == ["1982-12-25_Preop", "1982-12-25_Intraop"]
    assert sessions["session_index"].tolist() == [1, 2]
    assert set(sessions["session_date"]) == {"1982-12-25"}
    assert set(sessions["days_since_first_session"]) == {0}
    assert len(where(frame, "session_id", "1982-12-25_Preop")) == 3  # two MR + the SEG
    assert frame["problems"].str.contains("same-date studies kept apart").all()

    findings = _findings(root, tmp_path)
    kept = _kind(findings, "same_date_studies_kept_apart")
    assert kept[["severity", "session_id"]].values.tolist() == [
        ["info", "1982-12-25_Preop, 1982-12-25_Intraop"]
    ]
    assert not (findings["kind"] == "same_date_studies_merged").any()


def test_one_exam_split_into_studies_stays_one_session(tmp_path: Path) -> None:
    """UPENN-GBM: studies of one exam stay one session; another exam that day is its own."""
    root = tmp_path / "upenn"
    _study(root, "UPENN-GBM-00003", "r1", "BRAIN^ROUTINE", ["085151"])
    _study(root, "UPENN-GBM-00003", "r2", "BRAIN^ROUTINE", ["090046"])
    _study(root, "UPENN-GBM-00003", "s1", "BRAIN^SPECTROSCOPY", ["083325"])
    _study(root, "UPENN-GBM-00003", "s2", "BRAIN^SPECTROSCOPY", ["083851"])
    frame = build_series_index(root).frame
    sessions = frame.drop_duplicates("session_id").sort_values("session_index")
    # Ordered by scan time on the day: spectroscopy at 08:33, routine at 08:51.
    assert sessions["session_id"].tolist() == [
        "1982-12-25_BRAIN-SPECTROSCOPY",
        "1982-12-25_BRAIN-ROUTINE",
    ]
    assert frame.groupby("session_id")["study_uid"].nunique().tolist() == [2, 2]
    # The day stays one visit, and both exams are marked as sharing it.
    assert distinct(frame, "visit_id") == ["1982-12-25"]
    assert set(frame["study_relation"]) == {"separate exam"}

    findings = _findings(root, tmp_path)
    assert len(_kind(findings, "same_date_studies_kept_apart")) == 1
    assert not (findings["kind"] == "same_date_studies_merged").any()


def test_same_description_studies_of_one_day_are_one_exam(tmp_path: Path) -> None:
    """Two studies with one description and separate times are one exam split in two."""
    root = tmp_path / "upenn"
    _study(root, "UPENN-GBM-00003", "r1", "BRAIN^ROUTINE", ["085151"])
    _study(root, "UPENN-GBM-00003", "r2", "BRAIN^ROUTINE", ["090046"])
    frame = build_series_index(root).frame
    assert distinct(frame, "session_id") == ["1982-12-25"]
    assert set(frame["study_relation"]) == {"same exam"}
    assert frame["problems"].str.contains("one exam stored as 2 studies").all()


def test_interleaved_or_undescribed_studies_are_merged_silently(tmp_path: Path) -> None:
    """Timepoint words alone do not split studies whose scans interleave."""
    root = tmp_path / "mixed"
    _study(root, "P1", "a", "Preop", ["100000", "103000"])
    _study(root, "P1", "b", "Postop", ["101500"])
    # Same exam stored twice under two study UIDs (cmb-mml): identical times.
    _study(root, "P2", "a", "MRI_LSpine", ["104759", "110417"])
    _study(root, "P2", "b", "MRI_L_Spine", ["104759", "110417"])
    frame = build_series_index(root).frame
    assert distinct(where(frame, "subject_id", "P1"), "session_id") == ["1982-12-25"]
    assert distinct(where(frame, "subject_id", "P2"), "session_id") == ["1982-12-25"]
    findings = _findings(root, tmp_path)
    assert not findings["kind"].str.startswith("same_date_studies").any()


# --------------------------------------------------------------------------- #
# Enhanced multi-frame DICOM (dcm_qa_enh)
# --------------------------------------------------------------------------- #


def test_enhanced_multiframe_counts_slices_not_frames(tmp_path: Path) -> None:
    """520 frames of 40 positions are 40 slices; frames are reported apart."""
    root = tmp_path / "enh"
    write_enhanced(
        root / "dti.dcm",
        patient="P1",
        study_date="20200917",
        iop=AXIAL,
        frame_z=[3.0 * k for k in range(4)] * 3,
        description="DTI_PA-ortho",
    )
    # Siemens XA: one file per volume, each with the same 2 slice positions.
    uid = generate_uid()
    for volume in range(3):
        write_enhanced(
            root / "xa" / f"{volume}.dcm",
            patient="P1",
            study_date="20200917",
            iop=AXIAL,
            frame_z=[0.0, 2.4],
            series_uid=uid,
            description="REST1 w SMS",
        )
    frame = build_series_index(root).frame.set_index("series_description")
    dti = frame.loc["DTI_PA-ortho"]
    assert (dti["n_slices"], dti["n_frames"]) == (4, 12)
    assert dti["voxel_z_mm"] == 3.0
    assert "12 frames = 4 slice positions x 3" in dti["problems"]
    xa = frame.loc["REST1 w SMS"]
    assert (xa["n_slices"], xa["n_frames"]) == (2, 6)
    assert "6 frames in 3 files = 2 slice positions x 3" in xa["problems"]


def test_classic_dicom_reports_files_as_frames(tmp_path: Path) -> None:
    """For single-frame DICOM, n_frames is the number of instances."""
    root = tmp_path / "d"
    write_series(root / "a", patient="P1", study_date="20200101", description="T1", n=5)
    row = build_series_index(root).frame.iloc[0]
    assert (row["n_slices"], row["n_frames"]) == (5, 5)
