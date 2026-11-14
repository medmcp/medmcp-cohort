"""Focused tests for the gaps the layout-robustness corpus found (tests/layouts/).

Visit-date folders in every common format, shared PatientIDs, BIDS hygiene and
sidecar inheritance, shifted dates before 1926, and the reporting of damaged
files. Each test builds the smallest tree that shows one rule.
"""

from __future__ import annotations

import gzip
import json
import os
import struct
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import pytest

from medmcp_cohort.engine.dataset_index import (
    IgnoreRules,
    build_series_index,
    col,
    is_date_label,
    rows,
    session_label_date,
    summarise_index,
)
from medmcp_cohort.engine.deep_check import read_nifti_fully
from medmcp_cohort.tools.dataset import check_dataset, index_dataset
from tests.dataset_fixtures import SAGITTAL, by_file_name, write_nifti, write_series

# pydicom warns about the broken values these tests write on purpose.
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _findings(root: Path, tmp_path: Path, **options: object) -> pd.DataFrame:
    """Index *root* into a work folder and return check_dataset's findings."""
    out = tmp_path / "work"
    index_dataset(root, out)
    result = check_dataset(out, **options)  # type: ignore[arg-type]
    return pd.read_csv(result["discrepancies_path"], keep_default_na=False)


def _kind(findings: pd.DataFrame, kind: str) -> pd.DataFrame:
    return cast("pd.DataFrame", findings[findings["kind"] == kind])


# --------------------------------------------------------------------------- #
# Visit folders named by dates
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("label", "iso"),
    [
        ("15.01.2021", "2021-01-15"),
        ("5.1.2021", "2021-01-05"),
        ("2021_01_15", "2021-01-15"),
        ("2021.01.15", "2021-01-15"),
        ("2021-01-15", "2021-01-15"),
        ("2021-01-15 MRT Kopf", "2021-01-15"),
        ("2021-01-15T14:30:00", "2021-01-15"),
        ("ses-2021-01-15", "2021-01-15"),
        ("visit_15.01.2021", "2021-01-15"),
        ("20210115", "2021-01-15"),
        ("20210115_143000", "2021-01-15"),
        ("15-01-2021", "2021-01-15"),
        ("2161-03-02", "2161-03-02"),
    ],
)
def test_date_labels_in_every_common_format(label: str, iso: str) -> None:
    """One recogniser reads every common way to write a visit date in a folder name."""
    assert is_date_label(label)
    parsed, note = session_label_date(label)
    assert parsed is not None and parsed.isoformat() == iso
    assert note == ""


@pytest.mark.parametrize(
    "label",
    [
        "V1",
        "MSB-0231",
        "2021-01_15",
        "2021-01-150",
        "1.2.840.10008",
        "123456789",
        "ses-2018",
        "T1_2021",
        "0001.02.03",
    ],
)
def test_labels_that_are_not_dates(label: str) -> None:
    """Mixed separators, glued digits, UIDs and plain ids are not dates."""
    assert not is_date_label(label)
    assert session_label_date(label) == (None, "")


@pytest.mark.parametrize(
    ("label", "reason"),
    [("31.02.2021", "day 31"), ("2021_13_01", "month 13"), ("2021-04-31 MRT", "day 31")],
)
def test_impossible_date_labels_are_noted(label: str, reason: str) -> None:
    """A date-shaped label that is no real date stays a visit folder without a date."""
    assert is_date_label(label)
    parsed, note = session_label_date(label)
    assert parsed is None
    assert reason in note and "invalid date in session label" in note


@pytest.mark.parametrize(
    ("visits", "subject"),
    [
        (("15.01.2021", "20.07.2021"), "MSB-0231"),
        (("2021_01_15", "2021_07_20"), "P001"),
        (("2021-01-15 MRT Kopf", "2021-07-20 MRT Kopf"), "Mueller"),
        (("ses-2021-01-15", "ses-2021-07-20"), "MSB-0231"),
    ],
)
def test_date_folders_are_dated_visits(
    tmp_path: Path, visits: tuple[str, str], subject: str
) -> None:
    """Each date folder is a dated visit of the folder above it, never a subject."""
    for visit in visits:
        write_nifti(tmp_path / "data" / subject / visit / "T1.nii.gz", zooms=(1.0, 1.0, 3.0))
    frame = build_series_index(tmp_path / "data").frame
    assert set(frame["subject_id"]) == {subject}
    assert list(frame.sort_values("session_index")["session_date"]) == ["2021-01-15", "2021-07-20"]
    assert list(frame.sort_values("session_index")["days_since_first_session"]) == [0, 186]


def test_date_folder_with_a_subfolder_below(tmp_path: Path) -> None:
    """``MSB-0231/15.01.2021/nifti/T1.nii.gz``: the subject sits above the visit date."""
    write_nifti(tmp_path / "d" / "MSB-0231" / "15.01.2021" / "nifti" / "T1.nii.gz")
    frame = build_series_index(tmp_path / "d").frame
    assert (frame.iloc[0]["subject_id"], frame.iloc[0]["session_id"]) == ("MSB-0231", "15.01.2021")
    assert frame.iloc[0]["session_date"] == "2021-01-15"


def test_invalid_date_folder_is_an_undated_visit(tmp_path: Path) -> None:
    """``31.02.2021`` is still a visit folder; it has no date and a note says why."""
    write_nifti(tmp_path / "d" / "P001" / "31.02.2021" / "T1.nii.gz")
    write_nifti(tmp_path / "d" / "P001" / "20.07.2021" / "T1.nii.gz")
    frame = build_series_index(tmp_path / "d").frame
    bad = rows(frame, col(frame, "session_id") == "31.02.2021").iloc[0]
    assert bad["subject_id"] == "P001"
    assert bad["session_date"] == ""
    assert "invalid date in session label '31.02.2021' (day 31" in bad["problems"]


# --------------------------------------------------------------------------- #
# Shifted dates before 1926
# --------------------------------------------------------------------------- #


def _dicom_visits(root: Path, visits: dict[str, list[str]]) -> None:
    for patient, dates in visits.items():
        for number, day in enumerate(dates):
            write_series(
                root / patient / day,
                patient=patient,
                study_date=day,
                description="t1_mprage",
                study_uid=f"1.2.{patient[-1]}.{number}",
            )


def test_shifted_early_timelines_are_kept(tmp_path: Path) -> None:
    """Two or more distinct 1910s dates of one subject are a shifted timeline."""
    _dicom_visits(tmp_path, {"P001": ["19121101", "19120501"], "P002": ["20190101"]})
    frame = build_series_index(tmp_path).frame
    first = rows(frame, col(frame, "subject_id") == "P001").sort_values("session_index")
    assert list(first["session_date"]) == ["1912-05-01", "1912-11-01"]
    assert list(first["days_since_first_session"]) == [0, 184]
    assert not frame["problems"].str.contains("placeholder").any()


def test_consistently_shifted_dataset_keeps_lone_dates(tmp_path: Path) -> None:
    """All dates before 1931 and one subject with a timeline: lone dates are shifted too."""
    _dicom_visits(tmp_path, {"P001": ["19120501", "19121101"], "P002": ["19210303"]})
    frame = build_series_index(tmp_path).frame
    assert sorted(set(frame["session_date"])) == ["1912-05-01", "1912-11-01", "1921-03-03"]


def test_early_dates_without_any_timeline_stay_placeholders(tmp_path: Path) -> None:
    """openneuro-ds003688: one dated visit per subject around 1900, no interval anywhere."""
    _dicom_visits(tmp_path, {"P001": ["19120501"], "P002": ["18990623"]})
    frame = build_series_index(tmp_path).frame
    assert set(frame["session_date"]) == {""}
    assert frame["problems"].str.contains("placeholder date").all()


def test_lone_early_date_next_to_real_dates_is_a_placeholder(tmp_path: Path) -> None:
    """A single 1901 date in a dataset of 2019 visits is not a shifted visit."""
    _dicom_visits(tmp_path, {"P001": ["19010101"], "P002": ["20190101", "20190601"]})
    frame = build_series_index(tmp_path).frame
    lone = rows(frame, col(frame, "subject_id") == "P001").iloc[0]
    assert lone["session_date"] == ""
    assert lone["session_id"] == "1.2.1.0"
    assert "placeholder date 1901-01-01 ignored" in lone["problems"]


def test_placeholder_values_stay_placeholders_in_shifted_data(tmp_path: Path) -> None:
    """1900-01-01 is a placeholder even next to shifted dates; the others survive."""
    _dicom_visits(tmp_path, {"P001": ["19000101", "19120501", "19121101"]})
    frame = build_series_index(tmp_path).frame
    assert sorted(frame["session_date"]) == ["", "1912-05-01", "1912-11-01"]


def test_dates_of_the_1950s_are_untouched(tmp_path: Path) -> None:
    """UPenn-GBM-like shifted dates (1950s and 60s) next to real ones are plain dates."""
    _dicom_visits(tmp_path, {"P001": ["19530101"], "P002": ["20190101"]})
    frame = build_series_index(tmp_path).frame
    assert sorted(frame["session_date"]) == ["1953-01-01", "2019-01-01"]


# --------------------------------------------------------------------------- #
# Shared PatientIDs
# --------------------------------------------------------------------------- #


def _person(root: Path, folder: str, patient: str, study: str, day: str, **tags: str) -> None:
    write_series(
        root / folder,
        patient=patient,
        study_date=day,
        description="t1_mprage",
        study_uid=study,
        **cast("dict[str, Any]", tags),
    )


def test_placeholder_id_of_two_people_is_split_by_name(tmp_path: Path) -> None:
    """``ANONYMOUS`` with two PatientNames is two subjects and an error finding."""
    root = tmp_path / "d"
    _person(root, "Patient_A/s1", "ANONYMOUS", "1.2.1", "20230301", PatientName="SMITH^ANNA")
    _person(root, "Patient_B/s1", "ANONYMOUS", "1.2.2", "20230411", PatientName="MEYER^EVA")
    frame = build_series_index(root).frame
    assert sorted(frame["subject_id"]) == ["ANONYMOUS-p1", "ANONYMOUS-p2"]
    assert frame["problems"].str.contains("shared PatientID 'ANONYMOUS'").all()
    assert not frame["problems"].str.contains("SMITH", regex=False).any()
    shared = _kind(_findings(root, tmp_path), "shared_patient_id")
    assert len(shared) == 1
    assert shared.iloc[0]["severity"] == "error"
    assert shared.iloc[0]["value_b"] == "PatientName"


def test_placeholder_id_without_names_is_split_by_patient_folder(tmp_path: Path) -> None:
    """``0000`` everywhere, names blank: each top folder holding its own study is a person."""
    root = tmp_path / "d"
    _person(root, "Mueller/s1", "0000", "1.2.1", "20230301")
    _person(root, "Schmidt/s1", "0000", "1.2.2", "20230301")
    frame = build_series_index(root).frame
    assert frame["subject_id"].nunique() == 2
    assert frame["problems"].str.contains("by patient folder").all()


def test_name_variants_of_one_person_stay_together(tmp_path: Path) -> None:
    """ISPY1 ``1033^6657^ISPY1`` / ``1033^I-Spy1``; MRI-DIR names repeating a prefix."""
    root = tmp_path / "d"
    _person(root, "a", "ISPY1_1033", "1.2.1", "20230301", PatientName="1033^6657^ISPY1")
    _person(root, "b", "ISPY1_1033", "1.2.2", "20230302", PatientName="1033^I-Spy1")
    _person(root, "c", "PHANTOM", "1.2.3", "20230301", PatientName="MRI-DIR-phantom")
    _person(root, "d", "PHANTOM", "1.2.4", "20230302", PatientName="MRI-DIR-MRI-DIR-phantom")
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == ["ISPY1_1033", "PHANTOM"]


def test_same_person_exported_twice_stays_together(tmp_path: Path) -> None:
    """One real id, the name spelled with a middle name and other case: one person."""
    root = tmp_path / "d"
    _person(root, "a", "MS0231", "1.2.1", "20230301", PatientName="DOE^JOHN")
    _person(root, "b", "MS0231", "1.2.2", "20240301", PatientName="Doe^John^Allan")
    frame = build_series_index(root).frame
    assert set(frame["subject_id"]) == {"MS0231"}
    assert not frame["problems"].str.contains("shared PatientID").any()


def test_real_id_with_two_birth_dates_is_split(tmp_path: Path) -> None:
    """A reused id: same id, different PatientBirthDate."""
    root = tmp_path / "d"
    _person(root, "a", "12345", "1.2.1", "20230301", PatientBirthDate="19600101")
    _person(root, "b", "12345", "1.2.2", "20230302", PatientBirthDate="19810505")
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == ["12345-p1", "12345-p2"]
    assert frame["problems"].str.contains("by PatientBirthDate").all()


def test_one_named_person_with_jittered_birth_dates_stays_together(tmp_path: Path) -> None:
    """MIDI-B: one id, one name, a different birth date per study: one person."""
    root = tmp_path / "d"
    for number, birth in enumerate(("19400219", "19451203")):
        _person(
            root,
            f"s{number}",
            "5878505398",
            f"1.2.{number}",
            "20200101",
            PatientName="PAUL^KATHERINE",
            PatientBirthDate=birth,
        )
    assert set(build_series_index(root).frame["subject_id"]) == {"5878505398"}


def test_real_id_differing_only_in_sex_is_one_subject(tmp_path: Path) -> None:
    """Sex alone does not split a real id; check_dataset reports sex_differs instead."""
    root = tmp_path / "d"
    _person(root, "a", "12345", "1.2.1", "20230301", PatientSex="F")
    _person(root, "b", "12345", "1.2.2", "20240301", PatientSex="M")
    frame = build_series_index(root).frame
    assert set(frame["subject_id"]) == {"12345"}
    assert len(_kind(_findings(root, tmp_path), "sex_differs")) == 1


def test_pseudonym_with_digits_is_not_a_placeholder(tmp_path: Path) -> None:
    """``ANON0042`` in two top folders is one pseudonymised person, not a placeholder."""
    root = tmp_path / "d"
    _person(root, "2019/s1", "ANON0042", "1.2.1", "20190301")
    _person(root, "2020/s1", "ANON0042", "1.2.2", "20200301")
    frame = build_series_index(root).frame
    assert set(frame["subject_id"]) == {"ANON0042"}


# --------------------------------------------------------------------------- #
# BIDS: skipped folders, .bidsignore, sidecar inheritance
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("pattern", "path", "is_dir", "ignored"),
    [
        ("extra_data/", "extra_data", True, True),
        ("extra_data/", "extra_data", False, False),
        ("extra_data/", "sub-01/extra_data", True, True),
        ("sub-*/ses-*/qa/", "sub-01/ses-01/qa", True, True),
        ("sub-*/ses-*/qa/", "sub-01/qa", True, False),
        ("*_snr.nii.gz", "sub-01/anat/sub-01_snr.nii.gz", False, True),
        ("/notes.txt", "notes.txt", False, True),
        ("/notes.txt", "sub-01/notes.txt", False, False),
        ("**/physio", "sub-01/ses-01/physio", True, True),
        ("sub-0[12]", "sub-02", True, True),
        ("sub-0[12]", "sub-03", True, False),
    ],
)
def test_bidsignore_patterns(pattern: str, path: str, is_dir: bool, ignored: bool) -> None:
    """``.bidsignore`` follows gitignore: folders-only, anchored, any-depth and ``**`` rules."""
    rules = IgnoreRules.parse(Path("/ds"), f"# comment\n\n{pattern}\n")
    assert rules.ignores(Path("/ds") / path, is_dir=is_dir) is ignored


def test_bidsignore_negation_reincludes() -> None:
    """A later ``!`` pattern takes a file back."""
    rules = IgnoreRules.parse(Path("/ds"), "*.nii.gz\n!sub-01_T1w.nii.gz\n")
    assert rules.ignores(Path("/ds/sub-01/anat/sub-01_FLAIR.nii.gz"), is_dir=False)
    assert not rules.ignores(Path("/ds/sub-01/anat/sub-01_T1w.nii.gz"), is_dir=False)


def _bids(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text('{"Name": "t", "BIDSVersion": "1.9.0"}')


def test_bids_sourcedata_code_stimuli_and_ignored_files_are_skipped(tmp_path: Path) -> None:
    """Only sub-*/ is raw data; skipped folders and ignored files are listed as problems."""
    root = tmp_path / "bids"
    _bids(root)
    (root / ".bidsignore").write_text("extra/\n")
    write_nifti(root / "sub-01" / "anat" / "sub-01_T1w.nii.gz")
    write_series(
        root / "sourcedata" / "sub-01" / "dicom",
        patient="MS0231",
        study_date="20220101",
        description="t1",
    )
    write_nifti(root / "code" / "template.nii.gz")
    write_nifti(root / "stimuli" / "face.nii.gz")
    write_nifti(root / "extra" / "phantom.nii.gz")
    build = build_series_index(root)
    assert list(build.frame["subject_id"]) == ["sub-01"]
    skipped = {Path(p.path).name: p.kind for p in build.problems}
    assert skipped["sourcedata"] == skipped["code"] == skipped["stimuli"] == "bids_folder_skipped"
    assert skipped["extra"] == "bidsignored"


def test_sourcedata_outside_bids_is_ordinary_data(tmp_path: Path) -> None:
    """Without dataset_description.json a folder named sourcedata is walked as usual."""
    write_nifti(tmp_path / "d" / "sourcedata" / "P001" / "T1.nii.gz")
    assert len(build_series_index(tmp_path / "d").frame) == 1


def test_bids_sidecar_inheritance(tmp_path: Path) -> None:
    """Dataset-, subject- and file-level JSON merge top-down; the nearest value wins."""
    root = tmp_path / "bids"
    _bids(root)
    (root / "T1w.json").write_text(
        json.dumps({"RepetitionTime": 2.3, "MagneticFieldStrength": 3, "EchoTime": 0.003})
    )
    (root / "task-rest_bold.json").write_text(json.dumps({"RepetitionTime": 2.0}))
    (root / "task-motor_bold.json").write_text(json.dumps({"RepetitionTime": 1.0}))
    (root / "sub-01" / "sub-01_T1w.json").parent.mkdir(parents=True)
    (root / "sub-01" / "sub-01_T1w.json").write_text(
        json.dumps({"RepetitionTime": 2.4, "AcquisitionDateTime": "2022-02-02T08:00:00"})
    )
    write_nifti(root / "sub-01" / "anat" / "sub-01_T1w.nii.gz", sidecar={"EchoTime": 0.004})
    write_nifti(root / "sub-01" / "func" / "sub-01_task-rest_bold.nii.gz", shape=(4, 4, 4, 3))
    write_nifti(root / "sub-02" / "anat" / "sub-02_FLAIR.nii.gz")
    build = build_series_index(root)
    frame = by_file_name(build.frame)
    t1 = frame.loc["sub-01_T1w.nii.gz"]
    assert (t1["tr_ms"], t1["te_ms"], t1["field_strength_t"]) == (2400.0, 4.0, 3.0)
    assert t1["session_date"] == "2022-02-02"
    assert frame.loc["sub-01_task-rest_bold.nii.gz"]["tr_ms"] == 2000.0
    assert "no JSON sidecar" in frame.loc["sub-02_FLAIR.nii.gz"]["problems"]
    assert "no JSON sidecar" not in frame.loc["sub-01_T1w.nii.gz"]["problems"]
    assert not [p for p in build.problems if p.kind == "sidecar_without_image"]


def test_unused_subject_level_sidecar_is_still_an_orphan(tmp_path: Path) -> None:
    """A subject-level JSON that applies to no image is reported."""
    root = tmp_path / "bids"
    _bids(root)
    write_nifti(root / "sub-01" / "anat" / "sub-01_FLAIR.nii.gz", sidecar={})
    (root / "sub-01" / "sub-01_T1w.json").write_text("{}")
    orphans = [p for p in build_series_index(root).problems if p.kind == "sidecar_without_image"]
    assert [Path(p.path).name for p in orphans] == ["sub-01_T1w.json"]


# --------------------------------------------------------------------------- #
# Siemens MOSAIC
# --------------------------------------------------------------------------- #


def _mosaic(root: Path, per_mosaic: int | None) -> None:
    write_series(
        root,
        patient="P1",
        study_date="20200101",
        description="ep2d_bold_rest",
        n=5,
        ScanningSequence="EP",
        RepetitionTime=2000.0,
        EchoTime=30.0,
        ImageType=["ORIGINAL", "PRIMARY", "M", "ND", "MOSAIC"],
    )
    if per_mosaic is None:
        return
    for path in sorted(root.iterdir()):
        ds = pydicom.dcmread(path)
        ds.private_block(0x0019, "SIEMENS MR HEADER", create=True).add_new(0x0A, "US", per_mosaic)
        ds.save_as(path)


def test_mosaic_slices_come_from_number_of_images_in_mosaic(tmp_path: Path) -> None:
    """Each MOSAIC file is one volume; n_slices is the slice count per mosaic."""
    _mosaic(tmp_path / "d" / "bold", 36)
    row = build_series_index(tmp_path / "d").frame.iloc[0]
    assert (row["n_slices"], row["n_frames"]) == (36, 5)
    assert "MOSAIC" not in row["problems"]


def test_mosaic_without_slice_count_says_so(tmp_path: Path) -> None:
    """Without NumberOfImagesInMosaic or a CSA header, n_slices is unknown and noted."""
    _mosaic(tmp_path / "d" / "bold", None)
    row = build_series_index(tmp_path / "d").frame.iloc[0]
    assert (row["n_slices"], row["n_frames"]) == ("", 5)
    assert "MOSAIC: slices per mosaic not in the header" in row["problems"]


# --------------------------------------------------------------------------- #
# Damaged and unusual files
# --------------------------------------------------------------------------- #


def _t2(folder: Path, n: int = 4, description: str = "t2_tse_tra", **tags: object) -> str:
    return write_series(
        folder,
        patient="P1",
        study_date="20230301",
        description=description,
        n=n,
        study_uid="1.2.9",
        **cast("dict[str, Any]", tags),
    )


def _strip_preamble(path: Path, target: Path) -> None:
    """Write *path*'s dataset as a raw implicit-VR dataset (no preamble, no DICM)."""
    ds = pydicom.dcmread(path)
    del ds.file_meta
    ds.preamble = None
    target.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(target, implicit_vr=True, little_endian=True, enforce_file_format=False)


def test_raw_dicom_without_preamble_is_indexed(tmp_path: Path) -> None:
    """Raw datasets, with .dcm or without extension, are read with force and noted."""
    root = tmp_path / "d"
    _t2(tmp_path / "src", n=3)
    for number, path in enumerate(sorted((tmp_path / "src").iterdir())):
        _strip_preamble(path, (root / "s" / (f"IM{number}" if number else "a.dcm")))
    frame = build_series_index(root).frame
    assert len(frame) == 1 and frame.iloc[0]["n_slices"] == 3
    assert "3 file(s) without DICOM preamble" in frame.iloc[0]["problems"]
    assert len(_kind(_findings(root, tmp_path), "raw_dicom")) == 1


def test_dicom_cut_inside_pixel_data_is_reported(tmp_path: Path) -> None:
    """A file shorter than its PixelData element is a damaged instance."""
    root = tmp_path / "d"
    _t2(root / "s")
    last = sorted((root / "s").iterdir())[-1]
    last.write_bytes(last.read_bytes()[:-3])
    build = build_series_index(root)
    damaged = [p for p in build.problems if p.kind == "damaged_dicom"]
    assert [Path(p.path).name for p in damaged] == [last.name]
    assert "file ends inside PixelData (5 of 8 bytes present)" in damaged[0].detail
    assert "damaged instances" in build.frame.iloc[0]["problems"]
    found = _kind(_findings(root, tmp_path), "damaged_file")
    assert len(found) == 1 and found.iloc[0]["severity"] == "error"


def test_pixel_data_shorter_than_its_matrix(tmp_path: Path) -> None:
    """A complete file whose PixelData holds fewer bytes than Rows x Columns x bits."""
    root = tmp_path / "d"
    _t2(root / "s", n=1)
    path = next((root / "s").iterdir())
    ds = pydicom.dcmread(path)
    ds.PixelData = b"\x00\x00"
    ds.save_as(path)
    problems = build_series_index(root).problems
    assert any("PixelData holds 2 bytes" in p.detail for p in problems)


def test_image_without_pixel_data_and_geometry(tmp_path: Path) -> None:
    """An MR image instance without PixelData and without geometry is noted twice."""
    root = tmp_path / "d"
    _t2(root / "s", n=2)
    for path in (root / "s").iterdir():
        ds = pydicom.dcmread(path)
        del ds.PixelData, ds.ImageOrientationPatient, ds.ImagePositionPatient
        ds.save_as(path)
    problems = build_series_index(root).frame.iloc[0]["problems"]
    assert "no PixelData x2" in problems
    assert "no ImageOrientationPatient / ImagePositionPatient" in problems
    kinds = set(_findings(root, tmp_path)["kind"])
    assert {"damaged_file", "missing_geometry"} <= kinds


def test_secondary_capture_without_geometry_is_fine(tmp_path: Path) -> None:
    """Screenshots carry no patient geometry by design: no note."""
    root = tmp_path / "d"
    _t2(root / "s", n=1, SOPClassUID="1.2.840.10008.5.1.4.1.1.7", Modality="OT")
    path = next((root / "s").iterdir())
    ds = pydicom.dcmread(path)
    del ds.ImageOrientationPatient, ds.ImagePositionPatient
    ds.save_as(path)
    assert "geometry" not in build_series_index(root).frame.iloc[0]["problems"]


@pytest.mark.parametrize(
    ("charset", "text", "note"),
    [
        ("ISO_IR 192", "Schäd".encode("latin-1"), "is not valid UTF-8 although"),
        (None, "Schä".encode(), "holds non-ASCII bytes but no SpecificCharacterSet"),
        ("ISO_IR 100", "Schäd".encode("latin-1"), ""),
        ("ISO_IR 192", "Schäd".encode(), ""),
    ],
)
def test_text_that_does_not_fit_its_charset(
    tmp_path: Path, charset: str | None, text: bytes, note: str
) -> None:
    """Description bytes are checked against SpecificCharacterSet before decoding."""
    root = tmp_path / "d"
    _t2(root / "s", n=1, description="t2 XXXXX")
    path = next((root / "s").iterdir())
    ds = pydicom.dcmread(path)
    if charset is None:
        ds.pop("SpecificCharacterSet", None)
    else:
        ds.SpecificCharacterSet = charset
    ds.save_as(path)
    path.write_bytes(path.read_bytes().replace(b"XXXXX", text.ljust(5, b" ")[:6]))
    problems = build_series_index(root).frame.iloc[0]["problems"]
    if note:
        assert f"SeriesDescription {note}" in problems
    else:
        assert "SeriesDescription" not in problems


def test_description_longer_than_lo_allows(tmp_path: Path) -> None:
    """A 1011-character SeriesDescription is noted (LO allows 64)."""
    root = tmp_path / "d"
    _t2(root / "s", n=1, description="t2_tse_tra " + "x" * 1000)
    assert (
        "SeriesDescription has 1011 characters (LO allows 64)"
        in (build_series_index(root).frame.iloc[0]["problems"])
    )
    assert len(_kind(_findings(root, tmp_path), "text_encoding")) == 1


def _set(paths: list[Path], **tags: object) -> None:
    for path in paths:
        ds = pydicom.dcmread(path)
        for key, value in tags.items():
            setattr(ds, key, value)
        ds.save_as(path)


def test_stack_split_over_two_uids(tmp_path: Path) -> None:
    """Same number, description and geometry with consecutive positions: one stack."""
    root = tmp_path / "d"
    _t2(root / "s", n=6, SeriesNumber=3)
    _set(sorted((root / "s").iterdir())[3:], SeriesInstanceUID="1.2.3.4.5")
    frame = build_series_index(root).frame
    assert len(frame) == 2
    assert frame["problems"].str.contains("one stack split over 2 SeriesInstanceUIDs").all()
    assert len(_kind(_findings(root, tmp_path), "split_series")) == 2


def test_echoes_with_two_uids_are_not_a_split_stack(tmp_path: Path) -> None:
    """Two series covering the same positions (echoes, repeats) are not one stack."""
    root = tmp_path / "d"
    _t2(root / "a", n=3, SeriesNumber=3)
    _t2(root / "b", n=3, SeriesNumber=3)
    frame = build_series_index(root).frame
    assert not frame["problems"].str.contains("one stack split").any()


def test_two_series_sharing_one_uid(tmp_path: Path) -> None:
    """One UID carried by a T2 and a FLAIR (different descriptions and numbers)."""
    root = tmp_path / "d"
    uid = _t2(root / "a", n=3, SeriesNumber=2)
    _t2(root / "b", n=3, description="flair_tra", SeriesNumber=9)
    _set(sorted((root / "b").iterdir()), SeriesInstanceUID=uid)
    frame = build_series_index(root).frame
    assert len(frame) == 1
    problems = frame.iloc[0]["problems"]
    assert "SeriesInstanceUID shared by different series" in problems
    assert "SeriesDescription flair_tra / t2_tse_tra" in problems
    assert "SeriesNumber 2 / 9" in problems
    assert len(_kind(_findings(root, tmp_path), "shared_series_uid")) == 1


def test_mixed_matrix_sizes_in_one_series(tmp_path: Path) -> None:
    """2x2 and 4x4 instances under one UID."""
    root = tmp_path / "d"
    _t2(root / "s", n=4)
    for path in sorted((root / "s").iterdir())[2:]:
        ds = pydicom.dcmread(path)
        ds.Rows = ds.Columns = 4
        ds.PixelData = bytes(32)
        ds.save_as(path)
    assert (
        "mixed matrix sizes in one series: 2x2 x2, 4x4 x2"
        in (build_series_index(root).frame.iloc[0]["problems"])
    )


def test_mixed_planes_still_report_as_before(tmp_path: Path) -> None:
    """Mixed orientations keep their own note; no split-stack note appears."""
    root = tmp_path / "d"
    _t2(root / "s", n=4)
    _set(sorted((root / "s").iterdir())[2:], ImageOrientationPatient=SAGITTAL)
    problems = build_series_index(root).frame.iloc[0]["problems"]
    assert "series mixes several orientations" in problems
    assert "split" not in problems


def test_empty_and_unrecognised_files_without_extension(tmp_path: Path) -> None:
    """Zero-byte and non-DICOM extension-less files next to DICOM are listed; README is not."""
    root = tmp_path / "d"
    _t2(root / "P1" / "SE01", n=2)
    (root / "P1" / "SE02").mkdir()
    (root / "P1" / "SE02" / "IM0001").write_bytes(b"")
    (root / "P1" / "SE01" / "VERSION").write_text("export tool 1.2\n")
    (root / "README").write_text("study notes\n")
    build = build_series_index(root)
    kinds = {Path(p.path).name: p.kind for p in build.problems}
    assert kinds["IM0001"] == "empty_file"
    assert kinds["VERSION"] == "unrecognised_file"
    assert "README" not in kinds
    found = set(_findings(root, tmp_path)["kind"])
    assert {"empty_file", "unrecognised_file"} <= found


def test_folder_symlinks_are_reported_and_never_followed(tmp_path: Path) -> None:
    """A loop to the parent and a link to another folder: reported, not walked, no hang."""
    root = tmp_path / "d"
    write_nifti(root / "P001" / "visit1" / "T1.nii.gz")
    write_nifti(tmp_path / "elsewhere" / "T2.nii.gz")
    os.symlink("..", root / "P001" / "visit1" / "loop")
    os.symlink(tmp_path / "elsewhere", root / "P001" / "visit1" / "other")
    build = build_series_index(root)
    assert len(build.frame) == 1
    kinds = {Path(p.path).name: p.kind for p in build.problems}
    assert kinds["loop"] == "symlink_loop"
    assert kinds["other"] == "symlink_not_followed"


def test_nifti_with_short_voxel_data(tmp_path: Path) -> None:
    """``.nii``: the file size; ``.nii.gz``: the gzip trailer tells a short file cheaply."""
    root = tmp_path / "d" / "P001" / "visit1"
    write_nifti(root / "T2.nii", shape=(8, 8, 8))
    short = root / "T2.nii"
    short.write_bytes(short.read_bytes()[:400])
    write_nifti(root / "PD.nii.gz", shape=(8, 8, 8))
    cut = root / "PD.nii.gz"
    raw = gzip.decompress(cut.read_bytes())[:500]
    cut.write_bytes(gzip.compress(raw))
    build = build_series_index(tmp_path / "d")
    frame = by_file_name(build.frame)
    assert (
        "truncated: the file holds 400 bytes, the header needs 864"
        in frame.loc["T2.nii"]["problems"]
    )
    assert (
        "gzip stream ends with an uncompressed size of 500 bytes"
        in frame.loc["PD.nii.gz"]["problems"]
    )
    assert {p.kind for p in build.problems} >= {"damaged_nifti"}


def test_bad_gzip_crc_needs_the_deep_check(tmp_path: Path) -> None:
    """A wrong CRC with an intact trailer size is only found by reading to the end."""
    root = tmp_path / "d"
    # Large enough that reading the header does not reach the end of the stream.
    write_nifti(root / "P001" / "visit1" / "PD.nii.gz", shape=(32, 32, 32))
    path = root / "P001" / "visit1" / "PD.nii.gz"
    raw = gzip.compress(gzip.decompress(path.read_bytes()), mtime=0)
    path.write_bytes(raw[:-8] + struct.pack("<I", 0xDEADBEEF) + raw[-4:])
    assert build_series_index(root).frame.iloc[0]["problems"] == ""
    assert _kind(_findings(root, tmp_path), "damaged_file").empty
    deep = _kind(_findings(root, tmp_path / "deep", deep_check=True), "damaged_file")
    assert len(deep) == 1 and "CRC" in deep.iloc[0]["what"]


def test_nan_voxels_only_in_the_deep_check(tmp_path: Path) -> None:
    """NaN and inf voxels are counted by the deep check."""
    path = tmp_path / "nan.nii.gz"
    data = np.zeros((4, 4, 4), dtype=np.float32)
    data[0, 0, 0], data[1, 1, 1], data[2, 2, 2] = np.nan, np.inf, -np.inf
    nib.save(nib.Nifti1Image(data, np.diag([1.0, 1.0, 3.0, 1.0])), str(path))
    found = read_nifti_fully(path)
    assert [(f.kind, f.value) for f in found] == [("non_finite_voxels", "3")]
    write_nifti(tmp_path / "clean.nii.gz")
    assert read_nifti_fully(tmp_path / "clean.nii.gz") == []


def test_invalid_scaling_and_zero_affine(tmp_path: Path) -> None:
    """An infinite scl_inter and an all-zero affine are noted from the header."""
    root = tmp_path / "d" / "P001" / "visit1"
    root.mkdir(parents=True)
    scaled = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), np.eye(4))
    scaled.header["scl_slope"] = np.nan
    scaled.header["scl_inter"] = np.inf
    nib.save(scaled, str(root / "slope.nii.gz"))
    zero = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), None)
    zero.header.set_sform(np.zeros((4, 4)), code=2)
    zero.header.set_qform(None, code=0)
    nib.save(zero, str(root / "zero.nii.gz"))
    write_nifti(root / "plain.nii.gz")
    frame = by_file_name(build_series_index(tmp_path / "d").frame)
    assert "invalid scaling: scl_slope nan, scl_inter inf" in frame.loc["slope.nii.gz"]["problems"]
    assert "degenerate affine" in frame.loc["zero.nii.gz"]["problems"]
    assert frame.loc["plain.nii.gz"]["problems"] == ""
    kinds = set(_findings(tmp_path / "d", tmp_path)["kind"])
    assert {"invalid_scaling", "degenerate_affine"} <= kinds


# --------------------------------------------------------------------------- #
# File names and formats from the second dataset batch
# --------------------------------------------------------------------------- #


def test_dicom_with_any_suffix_and_gzip_compressed(tmp_path: Path) -> None:
    """``011-0001.img`` (DICM magic) and ``.dcm.gz`` instances are DICOM series."""
    root = tmp_path / "d"
    _t2(tmp_path / "a", n=3)
    _t2(tmp_path / "b", n=3)
    (root / "agfa").mkdir(parents=True)
    (root / "gz").mkdir()
    for number, path in enumerate(sorted((tmp_path / "a").iterdir())):
        (root / "agfa" / f"011-{number:04d}.img").write_bytes(path.read_bytes())
    for path in sorted((tmp_path / "b").iterdir()):
        (root / "gz" / f"{path.stem}.dcm.gz").write_bytes(gzip.compress(path.read_bytes()))
    frame = build_series_index(root).frame
    assert sorted(by_file_name(frame).index) == ["agfa", "gz"]
    assert set(frame["n_slices"]) == {3}
    assert not frame["problems"].str.contains("damaged").any()


def test_analyze_pair_is_not_dicom(tmp_path: Path) -> None:
    """An ``.img`` next to an ``.hdr`` is Analyze: one row from the header, no DICOM."""
    root = tmp_path / "d"
    root.mkdir()
    image = nib.AnalyzeImage(np.zeros((4, 4, 4), dtype=np.int16), np.diag([1.0, 1.0, 3.0, 1.0]))
    nib.save(image, str(root / "brain.img"))
    frame = build_series_index(root).frame
    assert list(frame["input_kind"]) == ["analyze"]
    assert frame.iloc[0]["n_slices"] == 4


@pytest.mark.parametrize("name", ["DIRFILE", "DICOMDIR-bigEnd", "DICOMDIR-empty.dcm"])
def test_media_directories_are_not_series(tmp_path: Path, name: str) -> None:
    """A media directory is recognised by its SOP class, whatever its name."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import UID, ExplicitVRLittleEndian

    root = tmp_path / "d"
    _t2(root / "s", n=2)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID("1.2.840.10008.1.3.10")
    meta.MediaStorageSOPInstanceUID = UID("1.2.3")
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.DirectoryRecordSequence = Sequence([])
    ds.save_as(root / name, enforce_file_format=True)
    build = build_series_index(root)
    assert len(build.frame) == 1
    assert not build.problems


def test_unrelated_instances_without_series_uid_are_kept_apart(tmp_path: Path) -> None:
    """No SeriesInstanceUID: a stack and a screenshot in one folder stay two rows."""
    root = tmp_path / "d"
    _t2(root / "s", n=3)
    _t2(
        tmp_path / "sc",
        n=1,
        description="Screen Save",
        Modality="OT",
        SOPClassUID="1.2.840.10008.5.1.4.1.1.7",
    )
    sc = next((tmp_path / "sc").iterdir())
    (root / "s" / "screen.dcm").write_bytes(sc.read_bytes())
    for path in (root / "s").iterdir():
        ds = pydicom.dcmread(path)
        del ds.SeriesInstanceUID
        ds.save_as(path)
    frame = build_series_index(root).frame
    assert sorted(frame["n_slices"]) == [1, 3]
    assert frame["problems"].str.contains("no SeriesInstanceUID").all()
    assert len(_kind(_findings(root, tmp_path), "missing_series_uid")) == 2


def test_other_formats_are_read_or_reported(tmp_path: Path) -> None:
    """MGH is indexed from its header, CIFTI is a non-image row, the rest are listed."""
    root = tmp_path / "d" / "P001" / "visit1"
    root.mkdir(parents=True)
    mgh = nib.MGHImage(cast("Any", np.zeros((4, 4, 4), dtype=np.float32)), np.eye(4))
    nib.save(mgh, str(root / "T1.mgz"))
    write_nifti(root / "curv.dscalar.nii")
    (root / "T2+orig.HEAD").write_text("x")
    (root / "T2+orig.BRIK").write_bytes(bytes(8))
    (root / "dwi.mif").write_text("mrtrix image\n")
    np.save(root / "x.npy", np.zeros(2))
    build = build_series_index(tmp_path / "d")
    frame = by_file_name(build.frame)
    assert frame.loc["T1.mgz"]["input_kind"] == "mgh"
    cifti = frame.loc["curv.dscalar.nii"]
    assert (cifti["input_kind"], cifti["object_kind"]) == ("cifti", "non_image")
    assert "CIFTI-2 grayordinate data" in cifti["problems"]
    unsupported = sorted(
        Path(p.path).name for p in build.problems if p.kind == "unsupported_image_format"
    )
    assert unsupported == ["T2+orig.HEAD", "dwi.mif", "x.npy"]
    assert not [p for p in build.problems if p.kind == "unreadable_nifti"]


def test_body_part_examined_is_not_a_date_column(tmp_path: Path) -> None:
    """IDC manifests: ``BodyPartExamined`` holds 'exam' but no date."""
    from medmcp_cohort.engine.table_inventory import describe_table

    path = tmp_path / "manifest.csv"
    path.write_text("PatientID,BodyPartExamined,ExamDate\nP1,BREAST,2020-01-01\n")
    info = describe_table(path, tmp_path)
    assert info.date_columns == ["ExamDate"]


# --------------------------------------------------------------------------- #
# Third batch: ids, mixed BIDS sessions, suffix vs description, key-value files
# --------------------------------------------------------------------------- #


def test_one_person_under_several_ids_is_reported_not_merged(tmp_path: Path) -> None:
    """CBIS-DDSM ids carry side and view; same name + birth date under two ids too."""
    root = tmp_path / "d"
    for number, patient in enumerate(
        (
            "Calc-Training_P_00016_LEFT_CC_2",
            "Mass-Test_P_00016_RIGHT_MLO",
            "Calc-Test_P_00020_LEFT_CC",
        )
    ):
        _person(root, patient, patient, f"1.2.{number}", "20200101")
    _person(
        root, "a", "A1", "1.3.1", "20200101", PatientName="DOE^JANE", PatientBirthDate="19700101"
    )
    _person(
        root, "b", "B7", "1.3.2", "20210101", PatientName="Doe^Jane", PatientBirthDate="19700101"
    )
    frame = build_series_index(root).frame
    assert frame["subject_id"].nunique() == 5  # nothing merged
    noted = frame.set_index("subject_id")["problems"]
    assert (
        "possibly one person under several PatientIDs" in noted["Calc-Training_P_00016_LEFT_CC_2"]
    )
    assert "Mass-Test_P_00016_RIGHT_MLO" in noted["Calc-Training_P_00016_LEFT_CC_2"]
    assert "several PatientIDs" not in noted["Calc-Test_P_00020_LEFT_CC"]
    assert "same PatientName and PatientBirthDate): B7" in noted["A1"]
    assert len(_kind(_findings(root, tmp_path), "split_patient_id")) == 4


def test_subject_level_bids_file_is_not_a_visit(tmp_path: Path) -> None:
    """``sub-01/anat/`` next to ``sub-01/ses-*/pet/`` (ds004869): two visits, not three."""
    root = tmp_path / "bids"
    _bids(root)
    write_nifti(root / "sub-01" / "anat" / "sub-01_T1w.nii.gz")
    for session in ("ses-baseline", "ses-blocked"):
        write_nifti(root / "sub-01" / session / "pet" / f"sub-01_{session}_pet.nii.gz")
    build = build_series_index(root)
    frame = by_file_name(build.frame)
    anat = frame.loc["sub-01_T1w.nii.gz"]
    assert anat["session_id"] == "" and pd.isna(anat["session_index"])
    assert "subject-level BIDS file" in anat["problems"]
    summary = summarise_index(build, root, root / "x.csv")
    assert summary["n_sessions"] == 2


def test_description_wins_over_a_contradicting_bids_suffix(tmp_path: Path) -> None:
    """``acq-FLAIR1_T1w`` whose SeriesDescription names FLAIR is FLAIR, noted and flagged."""
    root = tmp_path / "bids"
    _bids(root)
    anat = root / "sub-01" / "anat"
    write_nifti(
        anat / "sub-01_acq-FLAIR1_T1w.nii.gz",
        sidecar={"SeriesDescription": "cs_3D_Brain_VIEW_FLAIR_SHC"},
    )
    write_nifti(anat / "sub-01_T1w.nii.gz", sidecar={"SeriesDescription": "MPRAGE"})
    frame = by_file_name(build_series_index(root).frame)
    flair = frame.loc["sub-01_acq-FLAIR1_T1w.nii.gz"]
    assert (flair["sequence"], flair["sequence_confidence"]) == ("FLAIR", "medium")
    assert "BIDS suffix _T1w says T1" in flair["problems"]
    assert frame.loc["sub-01_T1w.nii.gz"]["sequence"] == "T1"  # a vendor term does not override
    assert len(_kind(_findings(root, tmp_path), "sequence_name_vs_content")) == 1


def test_field_map_named_after_its_sequence_stays_a_field_map(tmp_path: Path) -> None:
    """``fmap/*_dir-PA_epi`` with a diffusion description (ds006169) is a field map."""
    root = tmp_path / "bids"
    _bids(root)
    write_nifti(
        root / "sub-01" / "fmap" / "sub-01_dir-PA_epi.nii.gz",
        sidecar={"SeriesDescription": "SMS2_diff_b0_PA"},
    )
    frame = by_file_name(build_series_index(root).frame)
    assert frame.loc["sub-01_dir-PA_epi.nii.gz"]["sequence"] == "fieldmap"


def test_key_value_files_become_one_table(tmp_path: Path) -> None:
    """ACDC ``Info.cfg`` per patient folder is collected into one per-subject table."""
    root = tmp_path / "acdc"
    for patient, group in (("patient001", "DCM"), ("patient002", "NOR")):
        write_nifti(root / patient / f"{patient}_frame01.nii.gz")
        (root / patient / "Info.cfg").write_text(f"ED: 1\nES: 12\nGroup: {group}\nHeight: 184.0\n")
    (root / "notes.cfg").write_text("this is not\na key value file\n")
    out = tmp_path / "work"
    result = index_dataset(root, out)
    table = pd.read_csv(out / "key_values_Info.csv", dtype=str)
    assert list(table["subject"]) == ["patient001", "patient002"]
    assert list(table["Group"]) == ["DCM", "NOR"]
    listed = [t for t in result["tables"] if t["path"] == "key_values_Info.csv"]
    assert listed and listed[0]["subject_columns"] == ["subject"]


def test_mask_series_under_an_image_modality(tmp_path: Path) -> None:
    """An MG series described as ROI mask images, or with 1-bit pixels, is a mask."""
    root = tmp_path / "d"
    _t2(root / "roi", n=1, description="ROI mask images", Modality="MG")
    _t2(root / "bits", n=1, description="crop", Modality="MG", BitsStored=1)
    _t2(root / "full", n=1, description="full mammogram images", Modality="MG")
    frame = by_file_name(build_series_index(root).frame)
    for name in ("roi", "bits"):
        assert (frame.loc[name]["object_kind"], frame.loc[name]["sequence"]) == (
            "mask",
            "segmentation",
        )
    assert frame.loc["full"]["object_kind"] == "image"
