"""Tests for check_dataset: one synthetic tree per discrepancy rule (no downloads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import pytest

from medmcp_cohort.engine.dataset_check import FINDING_COLUMNS
from medmcp_cohort.tools.dataset import (
    CHECK_OFFER,
    check_dataset,
    index_dataset,
    summarize_dataset,
)
from tests.dataset_fixtures import (
    CORONAL,
    bids_tree,
    tilted,
    write_nifti,
    write_series,
)


def _check(root: Path, tmp_path: Path) -> pd.DataFrame:
    """Index *root* into a work folder, run the check and return the findings."""
    out = tmp_path / "work"
    index_dataset(root, out)
    result = check_dataset(out)
    findings = pd.read_csv(result["discrepancies_path"], keep_default_na=False)
    assert list(findings.columns) == list(FINDING_COLUMNS)
    return findings


def _of(findings: pd.DataFrame, kind: str) -> pd.DataFrame:
    return cast("pd.DataFrame", findings[findings["kind"] == kind])


def _sidecar(path: Path, **fields: object) -> dict[str, object]:
    return {"RepetitionTime": 4.0, "EchoTime": 0.1, **fields}


# --------------------------------------------------------------------------- #
# Name vs content
# --------------------------------------------------------------------------- #


def test_bids_suffix_contradicted_by_description(tmp_path: Path) -> None:
    """A ``_T2w`` file whose sidecar description says FLAIR is a warning."""
    findings = _check(bids_tree(tmp_path / "bids"), tmp_path)
    hit = _of(findings, "sequence_name_vs_content")
    assert len(hit) == 1
    row = hit.iloc[0]
    assert (row["severity"], row["subject_id"], row["value_a"]) == ("warning", "sub-02", "T2")
    assert "SeriesDescription 't2_tirm_tra_dark-fluid' says FLAIR" in row["what"]
    assert row["action"]


def test_dicom_name_contradicted_by_parameters(tmp_path: Path) -> None:
    """A series called T1 with long TR and TE is flagged with both values."""
    root = tmp_path / "d"
    write_series(
        root / "a",
        patient="P1",
        study_date="20200101",
        description="t1_se_tra",
        RepetitionTime=4000,
        EchoTime=100,
    )
    write_series(
        root / "b",
        patient="P1",
        study_date="20200101",
        description="t2_tse_tra",
        RepetitionTime=4000,
        EchoTime=100,
    )
    hit = _of(_check(root, tmp_path), "sequence_name_vs_content")
    assert hit["series"].tolist() == ["t1_se_tra"]
    assert "TR=4000 TE=100 suggest T2 weighting" in hit.iloc[0]["what"]


def test_plane_word_contradicted_by_orientation(tmp_path: Path) -> None:
    """'sag' on an axial stack is flagged; 'ax' on a tilted axial stack is not."""
    root = tmp_path / "d"
    write_series(
        root / "a",
        patient="P1",
        study_date="20200101",
        description="T2 tse sag",
        RepetitionTime=4000,
        EchoTime=100,
    )
    write_series(
        root / "b",
        patient="P1",
        study_date="20200101",
        description="T2 tse ax",
        iop=tilted(40.0),
        RepetitionTime=4000,
        EchoTime=100,
    )
    write_series(
        root / "c",
        patient="P1",
        study_date="20200101",
        description="T2 cor",
        iop=CORONAL,
        RepetitionTime=4000,
        EchoTime=100,
    )
    hit = _of(_check(root, tmp_path), "plane_name_vs_orientation")
    assert hit["series"].tolist() == ["T2 tse sag"]
    assert "name says sagittal, image orientation says axial" in hit.iloc[0]["what"]


def test_contrast_name_vs_agent_tag(tmp_path: Path) -> None:
    """Empty tag with 'KM' is a note, an agent with 'nativ' a warning, no tag nothing."""
    root = tmp_path / "d"
    day = "20200101"
    write_series(
        root / "a",
        patient="P1",
        study_date=day,
        description="T1 tra KM",
        ContrastBolusAgent="",
        RepetitionTime=500,
        EchoTime=10,
    )
    write_series(
        root / "b",
        patient="P1",
        study_date=day,
        description="T1 tra nativ",
        ContrastBolusAgent="Gadovist",
        RepetitionTime=500,
        EchoTime=10,
    )
    write_series(
        root / "c",
        patient="P1",
        study_date=day,
        description="T1 tra post",
        RepetitionTime=500,
        EchoTime=10,
    )
    hit = _of(_check(root, tmp_path), "contrast_name_vs_tag").set_index("series")
    assert hit["severity"].to_dict() == {"T1 tra nativ": "warning", "T1 tra KM": "info"}
    assert "present and empty" in str(hit.loc["T1 tra KM", "what"])


def test_body_part_vs_description(tmp_path: Path) -> None:
    """HEAD vs lumbar is a contradiction; cervical vs thoracic is adjacent and passes."""
    root = tmp_path / "d"
    day = "20200101"
    write_series(
        root / "a",
        patient="P1",
        study_date=day,
        description="T2 sag L-spine",
        BodyPartExamined="HEAD",
        iop=[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        RepetitionTime=4000,
        EchoTime=100,
    )
    write_series(
        root / "b",
        patient="P1",
        study_date=day,
        description="T2 tsp sag",
        BodyPartExamined="CSPINE",
        iop=[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        RepetitionTime=4000,
        EchoTime=100,
    )
    hit = _of(_check(root, tmp_path), "body_part_vs_description")
    assert hit["series"].tolist() == ["T2 sag L-spine"]
    assert "'HEAD' (head)" in hit.iloc[0]["what"]


# --------------------------------------------------------------------------- #
# Identity and dates
# --------------------------------------------------------------------------- #


def test_bids_subject_vs_sidecar_patient_id(tmp_path: Path) -> None:
    """In a layout where folders match PatientIDs, the one that does not is an error."""
    root = tmp_path / "bids"
    pairs = (("P01", "P01"), ("P02", "P02"), ("P03", "P03"), ("P05", "P05"), ("P04", "P07"))
    for folder, header in pairs:
        name = f"sub-{folder}_ses-01_T2w.nii.gz"
        write_nifti(
            root / f"sub-{folder}" / "ses-01" / "anat" / name,
            sidecar=_sidecar(root, PatientID=header),
        )
    hit = _of(_check(root, tmp_path), "subject_id_vs_header")
    assert len(hit) == 1
    row = hit.iloc[0]
    assert (row["severity"], row["subject_id"], row["value_a"], row["value_b"]) == (
        "error",
        "sub-P04",
        "sub-P04",
        "P07",
    )


def test_dicom_folder_vs_patient_id(tmp_path: Path) -> None:
    """A DICOM series filed under another patient's folder is an error."""
    root = tmp_path / "d"
    for patient in ("P1", "P2", "P3", "P4"):
        write_series(
            root / patient / "s1",
            patient=patient,
            study_date="20200101",
            description="T2 tra",
            RepetitionTime=4000,
            EchoTime=100,
        )
    write_series(
        root / "P5" / "s1",
        patient="P9",
        study_date="20200101",
        description="T2 tra",
        RepetitionTime=4000,
        EchoTime=100,
    )
    hit = _of(_check(root, tmp_path), "subject_id_vs_header")
    assert hit[["subject_id", "value_a", "value_b"]].values.tolist() == [["P9", "P5", "P9"]]


def test_anonymised_ids_are_not_findings(tmp_path: Path) -> None:
    """A placeholder PatientID shared by everyone says nothing about identity."""
    root = tmp_path / "bids"
    for folder in ("P01", "P02", "P03", "P04"):
        name = f"sub-{folder}_T2w.nii.gz"
        write_nifti(
            root / f"sub-{folder}" / "anat" / name, sidecar=_sidecar(root, PatientID="ANONYMOUS")
        )
    assert _of(_check(root, tmp_path), "subject_id_vs_header").empty


def _dated_sessions(root: Path, subject: str, sessions: dict[str, dict[str, object]]) -> None:
    for session, fields in sessions.items():
        name = f"{subject}_{session}_T2w.nii.gz"
        write_nifti(root / subject / session / "anat" / name, sidecar=_sidecar(root, **fields))


def test_session_order_same_date_sex_and_age(tmp_path: Path) -> None:
    """Labels against dates, two sessions on one day, sex and age across sessions."""
    root = tmp_path / "bids"
    _dated_sessions(
        root,
        "sub-01",
        {
            "ses-01": {
                "AcquisitionDateTime": "2021-03-01T10:00:00",
                "PatientSex": "F",
                "PatientAge": "050Y",
            },
            "ses-02": {
                "AcquisitionDateTime": "2020-03-01T10:00:00",
                "PatientSex": "F",
                "PatientAge": "049Y",
            },
        },
    )
    _dated_sessions(
        root,
        "sub-02",
        {
            "ses-01": {
                "AcquisitionDateTime": "2020-01-01T10:00:00",
                "PatientSex": "M",
                "PatientAge": "060Y",
            },
            "ses-02": {
                "AcquisitionDateTime": "2020-06-01T10:00:00",
                "PatientSex": "F",
                "PatientAge": "055Y",
            },
            "ses-03": {
                "AcquisitionDateTime": "2020-06-01T15:00:00",
                "PatientSex": "M",
                "PatientAge": "061Y",
            },
        },
    )
    findings = _check(root, tmp_path)
    order = _of(findings, "session_order_vs_dates")
    assert order[["subject_id", "session_id"]].values.tolist() == [["sub-01", "ses-01, ses-02"]]
    assert "ses-01 is dated 2021-03-01, after ses-02 dated 2020-03-01" in order.iloc[0]["what"]
    same = _of(findings, "same_date_sessions")
    assert same[["subject_id", "value_a", "value_b"]].values.tolist() == [
        ["sub-02", "ses-02, ses-03", "2020-06-01"]
    ]
    sex = _of(findings, "sex_differs")
    assert sex[["severity", "subject_id"]].values.tolist() == [["error", "sub-02"]]
    age = _of(findings, "age_backwards")
    assert age["subject_id"].tolist() == ["sub-02"]  # 60 -> 55; sub-01's 49 -> 50 is in date order
    assert "age 55" in age.iloc[0]["what"]


def test_placeholder_dates_and_missing_files(tmp_path: Path) -> None:
    """Placeholder dates, an image without and a sidecar without its partner, empty folders."""
    findings = _check(bids_tree(tmp_path / "bids"), tmp_path)
    placeholder = _of(findings, "placeholder_date")
    assert placeholder[["severity", "subject_id", "session_id"]].values.tolist() == [
        ["info", "sub-03", "ses-01"]
    ]
    assert "placeholder date 1900-01-01" in placeholder.iloc[0]["what"]
    assert sorted(_of(findings, "image_without_sidecar")["series"]) == [
        "sub-02_ses-01_T1w.nii.gz",
        "sub-03_ses-01_task-rest_bold.nii.gz",
        "sub-03_ses-02_T1w.nii.gz",
    ]  # the lesion mask has no sidecar either, which is normal for a mask
    assert _of(findings, "sidecar_without_image")["series"].tolist() == ["sub-02_ses-01_PDw.json"]
    assert _of(findings, "empty_folder")["series"].tolist() == ["dwi"]


# --------------------------------------------------------------------------- #
# Protocol and completeness
# --------------------------------------------------------------------------- #


def test_protocol_outlier_and_drift(tmp_path: Path) -> None:
    """One deviating series is an outlier; half the group deviating is drift, not outliers."""
    root = tmp_path / "d"
    sag = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]
    for i in range(6):
        patient = f"P{i}"
        tr = 9000 if i == 0 else 4000
        write_series(
            root / patient / "ax",
            patient=patient,
            study_date="20200101",
            description="T2 tse",
            RepetitionTime=tr,
            EchoTime=100,
        )
        tr_sag = 2000 if i < 3 else 4000
        write_series(
            root / patient / "sag",
            patient=patient,
            study_date="20200101",
            description="T2 tse",
            iop=sag,
            RepetitionTime=tr_sag,
            EchoTime=100,
        )
    out = tmp_path / "work"
    index_dataset(root, out)
    result = check_dataset(out)
    findings = pd.read_csv(result["discrepancies_path"], keep_default_na=False)
    outlier = _of(findings, "protocol_outlier")
    assert outlier[["severity", "subject_id"]].values.tolist() == [["info", "P0"]]
    assert "TR 9000 ms vs median 4000 ms" in outlier.iloc[0]["what"]
    assert any(note.startswith("MR T2 sagittal: TR varies") for note in result["protocol_notes"])


def test_missing_sequence_in_session(tmp_path: Path) -> None:
    """A session without the T2 that 5 of 6 sessions have is reported."""
    root = tmp_path / "d"
    for i in range(6):
        patient = f"P{i}"
        write_series(
            root / patient / "t1",
            patient=patient,
            study_date="20200101",
            description="t1_se_tra",
            RepetitionTime=500,
            EchoTime=10,
        )
        if i:
            write_series(
                root / patient / "t2",
                patient=patient,
                study_date="20200101",
                description="t2_tse_tra",
                RepetitionTime=4000,
                EchoTime=100,
            )
    hit = _of(_check(root, tmp_path), "missing_sequence")
    assert hit[["subject_id", "value_a"]].values.tolist() == [["P0", "T2"]]
    assert "5 of 6 sessions have one" in hit.iloc[0]["what"]


def test_series_integrity(tmp_path: Path) -> None:
    """A missing instance, a stray orientation and an uneven slice gap are each reported."""
    root = tmp_path / "d"
    write_series(
        root / "gap",
        patient="P1",
        study_date="20200101",
        description="T2 tra gap",
        n=6,
        RepetitionTime=4000,
        EchoTime=100,
    )
    (root / "gap" / "003.dcm").unlink()
    write_series(
        root / "mixed",
        patient="P1",
        study_date="20200101",
        description="T2 tra mixed",
        n=12,
        RepetitionTime=4000,
        EchoTime=100,
    )
    stray = pydicom.dcmread(root / "mixed" / "004.dcm")
    stray.ImageOrientationPatient = CORONAL
    stray.save_as(root / "mixed" / "004.dcm", enforce_file_format=True)
    findings = _check(root, tmp_path)
    missing = _of(findings, "missing_instances")
    assert missing[["series", "value_a"]].values.tolist() == [["T2 tra gap", 1]]
    assert _of(findings, "irregular_slice_spacing")["series"].tolist() == ["T2 tra gap"]
    assert _of(findings, "mixed_orientation")["series"].tolist() == ["T2 tra mixed"]


def test_duplicates_are_flagged_not_chosen(tmp_path: Path) -> None:
    """Same series in two studies is a warning; another station of a protocol is not."""
    root = tmp_path / "d"
    write_series(
        root / "s1" / "a",
        patient="P1",
        study_date="20200101",
        description="T2 tra",
        study_uid="1.2.1",
        RepetitionTime=4000,
        EchoTime=100,
    )
    write_series(
        root / "s2" / "a",
        patient="P1",
        study_date="20200101",
        description="T2 tra",
        study_uid="1.2.2",
        RepetitionTime=4000,
        EchoTime=100,
    )
    write_series(
        root / "s1" / "b",
        patient="P1",
        study_date="20200101",
        description="T2 sag",
        iop=[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        RepetitionTime=4000,
        EchoTime=100,
    )
    lower = root / "s1" / "c"
    write_series(
        lower,
        patient="P1",
        study_date="20200101",
        description="T2 sag",
        iop=[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        RepetitionTime=4000,
        EchoTime=100,
    )
    for file in sorted(lower.glob("*.dcm")):  # a second station 300 mm lower
        ds = pydicom.dcmread(file)
        ds.ImagePositionPatient = [float(ds.ImagePositionPatient[0]), 0.0, -300.0]
        ds.save_as(file, enforce_file_format=True)
    hit = _of(_check(root, tmp_path), "duplicate_series")
    assert hit[["severity", "series"]].values.tolist() == [["warning", "T2 tra"]]
    assert "each in a different study" in hit.iloc[0]["what"]
    assert len(list(root.rglob("*.dcm"))) == 12  # nothing was removed


def test_stored_twice_is_split_from_repeated_acquisitions(tmp_path: Path) -> None:
    """U8: same SeriesNumber + AcquisitionTime under other UIDs is a copy; a rescan is not."""
    root = tmp_path / "d"

    def write(folder: str, description: str, study: str, number: int, time: str) -> None:
        write_series(
            root / folder,
            patient="P1",
            study_date="20200101",
            description=description,
            study_uid=study,
            SeriesNumber=number,
            AcquisitionTime=time,
            RepetitionTime=4000,
            EchoTime=100,
        )

    # One acquisition sent twice, in two studies, the second copy renamed.
    write("a", "QS - Sag T2", "1.2.1", 5, "105021")
    write("b", "Sag T2>", "1.2.2", 5, "105021")
    # The same protocol acquired again later in the visit.
    write("c", "Ax T1", "1.2.1", 7, "110000")
    write("d", "Ax T1", "1.2.1", 9, "111500")
    out = tmp_path / "work"
    index_dataset(root, out)
    result = check_dataset(out)
    findings = pd.read_csv(result["discrepancies_path"], keep_default_na=False)
    stored = _of(findings, "duplicate_series")
    assert len(stored) == 1
    assert stored.iloc[0]["severity"] == "warning"
    assert "stored 2 times" in stored.iloc[0]["what"]
    assert "in 2 studies" in stored.iloc[0]["what"]
    assert "different descriptions" in stored.iloc[0]["what"]
    repeated = _of(findings, "repeated_series")
    assert len(repeated) == 1
    assert repeated.iloc[0]["severity"] == "info"
    assert "#7" in repeated.iloc[0]["what"] and "#9" in repeated.iloc[0]["what"]
    assert result["stored_twice"] == [
        {
            "subject_id": "P1",
            "session_id": "2020-01-01",
            "n_acquisitions": 1,
            "examples": stored.iloc[0]["series"],
        }
    ]
    assert len(result["repeated_acquisitions"]) == 1
    assert "STORED TWICE" in result["_render"]


def test_bids_copy_with_same_series_uid(tmp_path: Path) -> None:
    """Two NIfTI files with the same SeriesInstanceUID are a duplicate."""
    root = tmp_path / "bids"
    anat = root / "sub-01" / "ses-01" / "anat"
    for name in ("sub-01_ses-01_T2w.nii.gz", "sub-01_ses-01_run-02_T2w.nii.gz"):
        write_nifti(anat / name, sidecar=_sidecar(root, SeriesInstanceUID="1.2.3.4"))
    hit = _of(_check(root, tmp_path), "duplicate_series")
    assert len(hit) == 1
    assert "same SeriesInstanceUID" in hit.iloc[0]["what"]


def test_nifti_header_vs_sidecar_and_affines(tmp_path: Path) -> None:
    """Spacing contradicting the sidecar and qform vs sform are errors; ReconMatrixPE a note.

    ReconMatrixPE differs legitimately from the stored size on Philips exports and on
    resampled or cropped images (openneuro-ds004265, ds004869), so it is info.
    """
    root = tmp_path / "bids"
    anat = root / "sub-01" / "anat"
    write_nifti(
        anat / "sub-01_T2w.nii.gz",
        zooms=(1.0, 1.0, 1.0),
        shape=(4, 4, 4),
        sidecar=_sidecar(root, SpacingBetweenSlices=3.0, ReconMatrixPE=8, PhaseEncodingAxis="j"),
    )
    image = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.uint8), np.eye(4))
    shifted = np.eye(4)
    shifted[:3, 3] = [0.0, 0.0, 5.0]
    image.set_qform(shifted, code=1)
    image.set_sform(np.eye(4), code=1)
    nib.save(image, str(anat / "sub-01_T1w.nii.gz"))
    findings = _check(root, tmp_path)
    sidecar = _of(findings, "nifti_vs_sidecar")
    assert sorted(sidecar["value_a"]) == ["dimensions", "spacing"]
    severity = dict(zip(sidecar["value_a"], sidecar["severity"], strict=True))
    assert severity == {"dimensions": "info", "spacing": "error"}
    assert "SpacingBetweenSlices 3 mm vs NIfTI slice spacing 1 mm" in " ".join(sidecar["what"])
    affines = _of(findings, "qform_sform_mismatch")
    assert affines["series"].tolist() == ["sub-01_T1w.nii.gz"]
    assert "5.0 mm apart" in affines.iloc[0]["what"]


def test_mask_on_another_grid_than_its_image(tmp_path: Path) -> None:
    """A mask whose origin, shape or spacing matches no image of its session is a warning.

    Masks on the image grid pass, even beside a second image on another grid.
    """
    root = tmp_path / "case"
    root.mkdir()

    def save(name: str, shape: tuple[int, ...], zooms: tuple[float, ...], shift: float) -> None:
        affine = np.diag([*zooms, 1.0])
        affine[:3, 3] = [shift, 0.0, 0.0]
        data = np.zeros(shape, dtype=np.uint8)
        nib.save(nib.Nifti1Image(data, affine), str(root / name))

    save("FLAIR.nii.gz", (20, 20, 20), (1.0, 1.0, 1.0), 0.0)
    save("T1.nii.gz", (10, 10, 10), (2.0, 2.0, 2.0), 0.0)
    save("mask_ok.nii.gz", (20, 20, 20), (1.0, 1.0, 1.0), 0.0)
    save("mask_t1.nii.gz", (10, 10, 10), (2.0, 2.0, 2.0), 0.0)
    save("mask_origin.nii.gz", (20, 20, 20), (1.0, 1.0, 1.0), 30.0)
    save("mask_shape.nii.gz", (20, 20, 18), (1.0, 1.0, 1.0), 0.0)
    findings = _check(root, tmp_path)
    hit = _of(findings, "mask_grid_mismatch")
    assert sorted(hit["series"]) == ["mask_origin.nii.gz", "mask_shape.nii.gz"]
    assert set(hit["severity"]) == {"warning"}
    assert all(hit["action"])


def test_unknown_values_are_not_findings(tmp_path: Path) -> None:
    """NIfTI files without any metadata produce no discrepancy at all."""
    root = tmp_path / "raw"
    for patient in ("p1", "p2", "p3"):
        write_nifti(root / patient / "FLAIR.nii.gz")
        write_nifti(root / patient / "T1.nii.gz")
    assert _check(root, tmp_path).empty


# --------------------------------------------------------------------------- #
# Tool layer
# --------------------------------------------------------------------------- #


def test_check_dataset_result_and_offer(tmp_path: Path) -> None:
    """The result summarises by kind, shows a table, and the other tools offer the check."""
    root = bids_tree(tmp_path / "bids")
    indexed = index_dataset(root)
    assert CHECK_OFFER in indexed["_render"]
    assert CHECK_OFFER in summarize_dataset(root)["_render"]
    result = check_dataset(root)
    assert Path(result["discrepancies_path"]) == root / ".medmcp" / "discrepancies.csv"
    assert result["n_findings"] == sum(result["by_severity"].values())
    assert result["by_kind"][0]["severity"] in {"error", "warning"}
    assert result["summary"].startswith(f"Checked {indexed['n_series']} series: ")
    assert result["summary"] in result["_render"]
    lines = result["findings_table_markdown"].splitlines()
    assert lines[0] == "| severity | kind | subject_id | session_id | series | what |"
    assert "sequence_name_vs_content" in result["findings_table_markdown"]
    with pytest.raises(FileNotFoundError, match="index_dataset"):
        check_dataset(tmp_path / "elsewhere")


async def test_check_dataset_over_mcp(tmp_path: Path) -> None:
    """Registered with annotations and valid against its output schema."""
    from medmcp_cohort.server import mcp

    root = bids_tree(tmp_path / "bids")
    index_dataset(root)
    tools = {tool.name: tool for tool in mcp._tool_manager.list_tools()}  # pyright: ignore[reportPrivateUsage]  # no public sync accessor
    tool = tools["check_dataset"]
    assert tool.description.startswith("Use this when asked to check a dataset")
    assert tool.annotations is not None and tool.annotations.destructiveHint is False
    content, structured = cast(
        "tuple[list[object], dict[str, object]]",
        await mcp.call_tool("check_dataset", {"index_path": str(root)}),
    )
    assert (
        structured["n_findings"]
        == json.loads(cast("str", getattr(content[0], "text", "")))["n_findings"]
    )
