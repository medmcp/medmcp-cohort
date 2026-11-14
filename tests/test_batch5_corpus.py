"""Dataset batch 5: follow-up subjects, UID file names, mask picture stacks, dates, tables."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom

from medmcp_cohort.engine.dataset_index import (
    _nifti_vs_sidecar,  # pyright: ignore[reportPrivateUsage]
    build_series_index,
    followup_subjects,
    future_date_note,
)
from medmcp_cohort.engine.series_rules import AcquisitionParams, classify_sequence
from medmcp_cohort.engine.table_inventory import describe_table
from medmcp_cohort.tools.dataset import check_dataset, index_dataset
from tests.dataset_fixtures import where, write_nifti, write_series


def _problems(build: object, kind: str) -> list[str]:
    return [item.path for item in getattr(build, "problems") if item.kind == kind]  # noqa: B009


def _write_mhd(path: Path) -> None:
    """A tiny MetaImage header with its raw data file next to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.with_suffix(".raw")
    path.write_text(
        "ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
        "TransformMatrix = 1 0 0 0 1 0 0 0 1\nOffset = 0 0 0\nElementSpacing = 1 1 1\n"
        f"DimSize = 2 2 2\nElementType = MET_SHORT\nElementDataFile = {raw.name}\n"
    )
    raw.write_bytes(np.zeros(8, dtype=np.int16).tobytes())


# --------------------------------------------------------------------------- #
# M: a follow-up stored as a subject of its own (sub-009fu)
# --------------------------------------------------------------------------- #


def test_followup_subject_becomes_a_visit_of_the_base_subject(tmp_path: Path) -> None:
    """sub-009fu next to sub-009 is visit 'fu' of sub-009, joined to participants.tsv."""
    root = tmp_path / "ds"
    (root).mkdir()
    (root / "dataset_description.json").write_text('{"Name": "fu", "BIDSVersion": "1.9"}')
    (root / "participants.tsv").write_text("participant_id\tage\tsex\nsub-009\t50\tF\n")
    for subject in ("sub-009", "sub-009fu", "sub-020fu"):
        write_nifti(root / subject / "anat" / f"{subject}_T1w.nii.gz", sidecar={})
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == ["sub-009", "sub-020fu"]
    visits = where(frame, "subject_id", "sub-009").set_index("session_id")
    assert list(visits.sort_values("session_index").index) == ["baseline", "fu"]
    assert visits.loc["fu", "sex"] == "F"  # participants.tsv joined by the base id
    assert visits.loc["baseline", "age_at_scan"] == 50
    assert visits.loc["fu", "age_at_scan"] == ""  # the table holds the first visit's age
    assert "follow-up subject 'sub-009fu'" in str(visits.loc["fu", "problems"])
    # No base subject: sub-020fu stays a subject of its own.
    assert where(frame, "subject_id", "sub-020fu")["session_id"].tolist() == ["1"]


def test_followup_subjects_need_the_base_and_no_sessions(tmp_path: Path) -> None:
    """Only with the base subject present and no sessions on either side."""
    paths = [
        tmp_path / "sub-01" / "anat" / "sub-01_T1w.nii.gz",
        tmp_path / "sub-01fu" / "anat" / "sub-01fu_T1w.nii.gz",
        tmp_path / "sub-02" / "ses-1" / "anat" / "sub-02_ses-1_T1w.nii.gz",
        tmp_path / "sub-02fu" / "anat" / "sub-02fu_T1w.nii.gz",
        tmp_path / "derivatives" / "x" / "sub-03" / "sub-03_T1w.nii.gz",
        tmp_path / "sub-03fu" / "anat" / "sub-03fu_T1w.nii.gz",
        tmp_path / "sub-olf07fu2" / "anat" / "sub-olf07fu2_T1w.nii.gz",
        tmp_path / "sub-olf07" / "anat" / "sub-olf07_T1w.nii.gz",
    ]
    assert followup_subjects(tmp_path, paths) == {
        "sub-01fu": ("sub-01", "fu"),
        "sub-olf07fu2": ("sub-olf07", "fu2"),
    }


# --------------------------------------------------------------------------- #
# N: BIDS_ID subject columns; tables hidden by .bidsignore
# --------------------------------------------------------------------------- #


def test_bids_id_is_a_subject_column_and_delayed_recall_no_time(tmp_path: Path) -> None:
    """BIDS_ID names subjects; 'Rey_delayed' is a score, not a time span."""
    table = tmp_path / "participants_psychology.tsv"
    table.write_text("BIDS_ID\tRey_delayed\tdays_since_surgery\nsub-009\t12\t30\n")
    info = describe_table(table, tmp_path)
    assert info.subject_columns == ["BIDS_ID"]
    assert info.time_columns == ["days_since_surgery"]


def test_bidsignored_table_is_still_offered(tmp_path: Path) -> None:
    """A table listed in .bidsignore is still offered as a table."""
    root = tmp_path / "ds"
    write_nifti(root / "sub-01" / "anat" / "sub-01_T1w.nii.gz", sidecar={})
    (root / "dataset_description.json").write_text('{"Name": "x", "BIDSVersion": "1.9"}')
    (root / ".bidsignore").write_text("participant*\n")
    (root / "participants_clinical.csv").write_text("BIDS_ID,score\nsub-01,3\n")
    build = build_series_index(root)
    assert [table.path for table in build.tables] == ["participants_clinical.csv"]
    assert _problems(build, "bidsignored") == [str(root / "participants_clinical.csv")]


# --------------------------------------------------------------------------- #
# Q, V: dates inside one study and inside one series UID
# --------------------------------------------------------------------------- #


def test_series_acquired_after_the_study_date_is_noted(tmp_path: Path) -> None:
    """A CBCT acquired days after its study's date keeps the session, with a note."""
    root = tmp_path / "rt"
    # Past midnight: one day after the study date is not noted.
    write_series(
        root / "p1" / "ct",
        patient="P1",
        study_date="20111117",
        description="CT",
        n=1,
        AcquisitionDate="20111118",
    )
    write_series(
        root / "p1" / "cbct",
        patient="P1",
        study_date="20111117",
        description="CBCT fraction 1",
        n=1,
        AcquisitionDate="20111205",
    )
    frame = build_series_index(root).frame
    assert frame["session_id"].nunique() == 1  # the study stays one session
    cbct = where(frame, "series_description", "CBCT fraction 1")
    assert "acquired 2011-12-05 (+18 days from StudyDate 2011-11-17)" in cbct["problems"].iloc[0]
    assert "acquired" not in where(frame, "series_description", "CT")["problems"].iloc[0]


def test_one_series_uid_over_several_dates_is_noted(tmp_path: Path) -> None:
    """One SeriesInstanceUID over two dates (one in the future) is noted."""
    folder = tmp_path / "us" / "series"
    write_series(folder, patient="P1", study_date="19910101", description="US", n=2)
    second = pydicom.dcmread(folder / "001.dcm")
    second.StudyDate = "21540101"
    second.save_as(folder / "001.dcm")
    frame = build_series_index(tmp_path / "us").frame
    assert len(frame) == 1
    note = str(frame["problems"].iloc[0])
    assert (
        "instances of one SeriesInstanceUID disagree (2 dates from 1991-01-01 to 2154-01-01" in note
    )
    assert "date 2154-01-01 lies in the future" in note


def test_future_date_note() -> None:
    """Dates after today are flagged, today and empty values are not."""
    assert future_date_note("2026-11-15", today=date(2026, 11, 14)).startswith("date 2026-11-15")
    assert future_date_note("2026-11-14", today=date(2026, 11, 14)) == ""
    assert future_date_note("") == ""


# --------------------------------------------------------------------------- #
# S: Siemens TWIST / dynamic 3D FLASH
# --------------------------------------------------------------------------- #


def test_twist_dynamic_series_is_dce() -> None:
    """TWIST and fldyn3d series are DCE (perfusion); a TWIST MRA stays angio."""
    params = AcquisitionParams(tr_ms=6.1, te_ms=2.9, scanning_sequence="GR")
    for texts in (
        [("description", "twist_20s_dyn_TRA (h20 ex B17)_TT=49.6s")],
        [("description", "breast tra"), ("sequence_name", "fldyn3d1")],
    ):
        label = classify_sequence(texts, modality="MR", params=params)
        assert label.label == "perfusion", label
    angio = classify_sequence([("description", "twist_mra_dyn")], modality="MR")
    assert angio.label == "angio"


def test_deprecated_flash_suffix_reads_as_low_confidence_t1() -> None:
    """The deprecated BIDS suffix FLASH gives T1 at low confidence."""
    label = classify_sequence([], modality="MR", bids_suffix="FLASH")
    assert (label.label, label.confidence) == ("T1", "low")


# --------------------------------------------------------------------------- #
# T: masks stored as picture slice stacks
# --------------------------------------------------------------------------- #


def test_png_mask_stack_is_reported_next_to_its_series(tmp_path: Path) -> None:
    """A Ground/ folder of PNG slices is reported and noted on its series."""
    root = tmp_path / "chaos"
    write_series(root / "CT" / "1" / "DICOM_anon", patient="1", study_date="", description="CT")
    ground = root / "CT" / "1" / "Ground"
    ground.mkdir(parents=True)
    for i in range(3):
        (ground / f"liver_GT_{i:03d}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    build = build_series_index(root)
    assert _problems(build, "mask_slice_stack") == [str(ground)]
    assert "picture slice stack in 'Ground/' (3 slices)" in build.frame["problems"].iloc[0]


# --------------------------------------------------------------------------- #
# U: files named by a DICOM UID (LUNA16)
# --------------------------------------------------------------------------- #


def test_uid_named_files_are_one_scan_each_and_masks_pair(tmp_path: Path) -> None:
    """LUNA16-style UID file names: one subject per file, masks in seg-* folders."""
    root = tmp_path / "luna"
    uids = ["1.3.6.1.4.1.14519.5.2.1.6279.6001.1001", "1.3.6.1.4.1.14519.5.2.1.6279.6001.1002"]
    for uid in uids:
        _write_mhd(root / "subset0" / f"{uid}.mhd")
        _write_mhd(root / "seg-lungs-LUNA16" / f"{uid}.mhd")
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == uids
    masks = frame[frame["path"].str.contains("seg-lungs")]
    assert set(masks["object_kind"]) == {"mask"}
    assert set(masks["sequence"]) == {"segmentation"}
    scans = frame[frame["path"].str.contains("subset0")]
    assert set(scans["object_kind"]) == {"image"}
    assert all("file named by a DICOM UID" in str(note) for note in scans["problems"])


# --------------------------------------------------------------------------- #
# W: JSON clinical tables
# --------------------------------------------------------------------------- #


def test_json_clinical_table_is_offered_flattened(tmp_path: Path) -> None:
    """A JSON list of records is offered as a table, nested fields flattened."""
    root = tmp_path / "kits"
    write_nifti(root / "case_00000" / "imaging.nii.gz")
    records = [
        {"case_id": "case_00000", "age": 60, "comorbidities": {"copd": False}},
        {"case_id": "case_00001", "age": 70, "comorbidities": {"copd": True}},
    ]
    (root / "kits.json").write_text(json.dumps(records))
    (root / "config.json").write_text('{"not": "a table"}')
    out = tmp_path / "work"
    result = index_dataset(root, out)
    tables = pd.read_csv(str(result["tables_path"]), keep_default_na=False)
    assert tables["path"].tolist() == ["json_table_kits.csv"]
    assert tables["subject_columns"].tolist() == ["case_id"]
    flat = pd.read_csv(out / "json_table_kits.csv", keep_default_na=False, dtype=str)
    assert flat["comorbidities.copd"].tolist() == ["False", "True"]


# --------------------------------------------------------------------------- #
# Y: MRIQC results below derivatives/ are not orphan sidecars
# --------------------------------------------------------------------------- #


def test_derivative_json_is_no_orphan_sidecar(tmp_path: Path) -> None:
    """MRIQC JSON below derivatives/ is not an orphan sidecar; a raw one is."""
    root = tmp_path / "ds"
    write_nifti(root / "sub-01" / "anat" / "sub-01_T1w.nii.gz", sidecar={})
    (root / "sub-01" / "anat" / "sub-01_T2w.json").write_text("{}")
    mriqc = root / "derivatives" / "mriqc" / "sub-01" / "anat"
    mriqc.mkdir(parents=True)
    (mriqc / "sub-01_T1w.json").write_text('{"cjv": 0.4}')
    build = build_series_index(root)
    assert _problems(build, "sidecar_without_image") == [
        str(root / "sub-01" / "anat" / "sub-01_T2w.json")
    ]


# --------------------------------------------------------------------------- #
# ReconMatrixPE of a resliced image; duplicates without a SeriesNumber
# --------------------------------------------------------------------------- #


def test_recon_matrix_follows_the_dicom_row_direction() -> None:
    """ReconMatrixPE is compared along the NIfTI axis of the DICOM phase direction."""
    # Sagittal 3D T1 stored slice axis first (340 x 512 x 512, RAS): the DICOM rows
    # run anterior, which is NIfTI axis 1, not axis 0.
    image = nib.Nifti1Image(np.zeros((34, 51, 52), dtype=np.uint8), np.eye(4))
    sidecar = {
        "ReconMatrixPE": 51,
        "PhaseEncodingAxis": "i",
        "ImageOrientationPatientDICOM": [0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
    }
    assert _nifti_vs_sidecar(image, (34, 51, 52), [1.0, 1.0, 1.0], sidecar) == []
    sidecar["ReconMatrixPE"] = 34
    issues = _nifti_vs_sidecar(image, (34, 51, 52), [1.0, 1.0, 1.0], sidecar)
    assert issues == [
        "dimensions: sidecar ReconMatrixPE 34 vs NIfTI size 51 along PhaseEncodingAxis i "
        "(voxel axis 1)"
    ]


def test_check_survives_copies_without_series_number(tmp_path: Path) -> None:
    """Copies with an acquisition time but no SeriesNumber do not crash the check."""
    root = tmp_path / "ds"
    for run, uid in ((1, "1.2.3.1"), (2, "1.2.3.2")):
        write_nifti(
            root / "sub-01" / "anat" / f"sub-01_run-0{run}_T1w.nii.gz",
            sidecar={"AcquisitionTime": "10:00:00", "SeriesInstanceUID": uid},
        )
    out = tmp_path / "work"
    index_dataset(root, out)
    result = check_dataset(out)
    assert result["n_findings"] >= 0
