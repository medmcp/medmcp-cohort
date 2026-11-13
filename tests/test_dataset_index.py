"""Tests for the dataset index: synthetic DICOM, NIfTI and BIDS trees (no downloads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast, get_args

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid

from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS, build_series_index, parse_date
from medmcp_cohort.engine.dataset_query import load_index
from medmcp_cohort.engine.geometry import plane_from_affine, plane_from_iop
from medmcp_cohort.engine.series_rules import (
    SEQUENCE_LABELS,
    AcquisitionParams,
    classify_contrast,
    classify_sequence,
)
from medmcp_cohort.tools.dataset import (
    SequenceName,
    index_dataset,
    select_series,
    summarize_dataset,
)

AXIAL = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
CORONAL = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
SAGITTAL = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]
MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
ENHANCED_MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4.1"


def _where(frame: pd.DataFrame, column: str, value: str) -> pd.DataFrame:
    """Rows of *frame* whose *column* equals *value*."""
    return cast("pd.DataFrame", frame[frame[column] == value])


def _distinct(frame: pd.DataFrame, column: str) -> list[str]:
    """Sorted distinct values of a column."""
    return sorted({str(value) for value in frame[column]})


def _by_file_name(frame: pd.DataFrame) -> pd.DataFrame:
    """Index *frame* by the file name of each row's path."""
    return frame.set_index(pd.Index([Path(str(path)).name for path in frame["path"]]))


def _tilted(degrees: float) -> list[float]:
    """Axial orientation tilted about the left-right axis by *degrees*."""
    angle = np.radians(degrees)
    return [1.0, 0.0, 0.0, 0.0, float(np.cos(angle)), float(np.sin(angle))]


def _base_dataset(sop_class: str, **tags: object) -> Dataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID(sop_class)
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.Rows = ds.Columns = 2
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    for key, value in tags.items():
        setattr(ds, key, value)
    return ds


def _write_series(
    folder: Path,
    *,
    patient: str,
    study_date: str,
    description: str,
    iop: list[float] | None = None,
    n: int = 3,
    study_uid: str | None = None,
    **tags: object,
) -> str:
    """Write a classic single-frame DICOM series of *n* instances; return its UID."""
    folder.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    orientation = AXIAL if iop is None else iop
    normal = np.cross(orientation[:3], orientation[3:])
    for i in range(n):
        ds = _base_dataset(
            MR_STORAGE,
            PatientID=patient,
            StudyDate=study_date,
            StudyInstanceUID=study_uid or f"1.2.3.{patient[-1]}.{study_date or 0}",
            SeriesInstanceUID=series_uid,
            SeriesDescription=description,
            InstanceNumber=i + 1,
            ImageOrientationPatient=orientation,
            ImagePositionPatient=[float(v) for v in normal * 4.0 * i],
            PixelSpacing=[0.5, 0.5],
            SliceThickness=3.0,
            **tags,
        )
        ds.PixelData = np.zeros((2, 2), dtype=np.uint16).tobytes()
        ds.save_as(folder / f"{i:03d}.dcm", enforce_file_format=True)
    return series_uid


def _write_enhanced(path: Path, *, patient: str, study_date: str, iop: list[float]) -> None:
    """Write an enhanced multi-frame MR file with orientation in the shared groups."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = _base_dataset(
        ENHANCED_MR_STORAGE,
        PatientID=patient,
        StudyDate=study_date,
        StudyInstanceUID="1.2.3.9",
        SeriesInstanceUID=generate_uid(),
        SeriesDescription="3D T1 MPRAGE",
        NumberOfFrames=4,
    )
    orientation = Dataset()
    orientation.ImageOrientationPatient = iop
    measures = Dataset()
    measures.PixelSpacing = [1.0, 1.0]
    measures.SliceThickness = 1.0
    shared = Dataset()
    shared.PlaneOrientationSequence = Sequence([orientation])
    shared.PixelMeasuresSequence = Sequence([measures])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    ds.PixelData = np.zeros((4, 2, 2), dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)


def _write_nifti(
    path: Path,
    *,
    zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
    shape: tuple[int, ...] = (4, 4, 4),
    sidecar: dict[str, object] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([*zooms, 1.0])
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine), str(path))
    if sidecar is not None:
        path.with_name(path.name.replace(".nii.gz", ".json")).write_text(json.dumps(sidecar))


def _dicom_tree(root: Path) -> Path:
    """Two patients; P1 has two study dates 30 days apart."""
    _write_series(
        root / "P1" / "s1" / "t1",
        patient="P1",
        study_date="20200101",
        description="t1_mprage_sag",
        iop=SAGITTAL,
        RepetitionTime=2000,
        EchoTime=3,
        MRAcquisitionType="3D",
    )
    _write_series(
        root / "P1" / "s1" / "flair",
        patient="P1",
        study_date="20200101",
        description="t2_tirm_tra_dark-fluid",
        RepetitionTime=9000,
        EchoTime=90,
        InversionTime=2500,
        MRAcquisitionType="2D",
    )
    _write_series(
        root / "P1" / "s2" / "t1km",
        patient="P1",
        study_date="20200131",
        description="t1_se_tra KM",
        RepetitionTime=500,
        EchoTime=10,
        ContrastBolusAgent="Gadovist",
    )
    _write_series(
        root / "P1" / "s2" / "oblique",
        patient="P1",
        study_date="20200131",
        description="t2_tse_obl",
        iop=_tilted(40.0),
        RepetitionTime=4000,
        EchoTime=100,
    )
    _write_series(
        root / "P2" / "s1" / "loc",
        patient="P2",
        study_date="20210505",
        description="localizer",
        n=1,
        ImageType=["ORIGINAL", "PRIMARY", "LOCALIZER"],
    )
    _write_series(
        root / "P2" / "s1" / "cor",
        patient="P2",
        study_date="20210505",
        description="T2 TSE cor MPR",
        iop=CORONAL,
        ImageType=["DERIVED", "SECONDARY", "MPR"],
        RepetitionTime=4000,
        EchoTime=100,
    )
    _write_enhanced(
        root / "P2" / "s1" / "enh" / "enh.dcm", patient="P2", study_date="20210505", iop=CORONAL
    )
    (root / "P2" / "s1" / "broken").mkdir(parents=True)
    (root / "P2" / "s1" / "broken" / "bad.dcm").write_bytes(b"this is not DICOM at all")
    (root / "P2" / "empty").mkdir()
    return root


def _bids_tree(root: Path) -> Path:
    """Three subjects; sub-01 has dated sessions 100 days apart, sub-03 placeholders."""
    root.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "Toy BIDS"}))
    (root / "participants.tsv").write_text(
        "participant_id\tsex\tage\nsub-01\tF\t41\nsub-02\tM\t55\nsub-03\tF\tn/a\n"
    )
    for session, when in (
        ("ses-01", "2025-09-01T13:21:0.530000"),
        ("ses-02", "2025-12-10T09:05:11"),
    ):
        anat = root / "sub-01" / session / "anat"
        _write_nifti(
            anat / f"sub-01_{session}_ce-gd_T1w.nii.gz",
            zooms=(0.5, 0.5, 3.0),
            sidecar={
                "AcquisitionDateTime": when,
                "SeriesDescription": "t1_se_cor",
                "ImageOrientationPatientDICOM": CORONAL,
                "RepetitionTime": 0.5,
                "EchoTime": 0.01,
                "MRAcquisitionType": "2D",
                "Manufacturer": "Siemens",
                "MagneticFieldStrength": 3,
            },
        )
        _write_nifti(
            anat / f"sub-01_{session}_FLAIR.nii.gz",
            sidecar={"AcquisitionDateTime": when, "RepetitionTime": 9.0, "EchoTime": 0.09},
        )
    # A FLAIR mislabelled as T2w: the description contradicts the suffix.
    _write_nifti(
        root / "sub-02" / "ses-01" / "anat" / "sub-02_ses-01_T2w.nii.gz",
        zooms=(1.0, 1.0, 5.0),
        sidecar={"SeriesDescription": "t2_tirm_tra_dark-fluid", "AcquisitionDate": "2024-02-02"},
    )
    # Image without sidecar, non-BIDS derivative folder, empty datatype folder.
    _write_nifti(root / "sub-02" / "ses-01" / "anat" / "sub-02_ses-01_T1w.nii.gz")
    _write_nifti(root / "sub-02" / "ses-01" / "lesions" / "lesion_mask.nii.gz")
    (root / "sub-02" / "ses-01" / "dwi").mkdir()
    # Sidecar without image.
    (root / "sub-02" / "ses-01" / "anat" / "sub-02_ses-01_PDw.json").write_text("{}")
    # Placeholder dates in scans.tsv, 4D file.
    func = root / "sub-03" / "ses-01" / "func"
    _write_nifti(func / "sub-03_ses-01_task-rest_bold.nii.gz", shape=(4, 4, 4, 5), zooms=(2, 2, 2))
    (root / "sub-03" / "ses-01" / "sub-03_ses-01_scans.tsv").write_text(
        "filename\tacq_time\nfunc/sub-03_ses-01_task-rest_bold.nii.gz\t1900-01-01T00:00:00\n"
    )
    _write_nifti(root / "sub-03" / "ses-02" / "anat" / "sub-03_ses-02_T1w.nii.gz")
    return root


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("t2_tirm_tra_dark-fluid", "FLAIR"),
        ("t2_Flair_axial: Processed_CaPTk", "FLAIR"),
        ("T2 STIR SAG LSP", "STIR"),
        ("Ax T2 FRFSE", "T2"),
        ("_T2_t2_spc_rst_tra_p2_iso", "T2"),
        ("3D FIESTA HIGH RESOLUTION", "T2"),
        ("T2W_DRIVE_HR Tra", "T2"),
        ("t1_mprage_sag_p2_iso", "T1"),
        ("Ax FSPGR BRAVO+C", "T1"),
        ("t1_vibe_fs_tra_p2_post Gad", "T1"),
        ("sT1W_2mm", "T1"),
        ("ep2d_diff_MDDW_IPAT", "DWI"),
        ("RAPID Sag DWI-ADC", "ADC"),
        ("ep2d_perf 12 CC BOLUS", "perfusion"),
        ("SWI_Images", "SWI"),
        ("T2 Axial mFFE_TRA_Stack SAT", "T2star"),
        ("t2*_gre_tra", "T2star"),
        ("COR PD FS", "PD"),
        ("sCsp Mdix .15", "DIXON"),
        ("ep2d_bold_rest", "bold"),
        ("Ax fMRI HB8 80sl seq asc", "bold"),
        ("DT_HIGH_32DIR", "DWI"),
        ("AAHead_Scout_MPR_cor", "localizer"),
        ("3-pl LOC", "localizer"),
        ("TOF_3D_multi-slab", "angio"),
        ("SWIP REF", "calibration"),
        ("PhoenixZIPReport", "unknown"),
    ],
)
def test_sequence_from_description(description: str, expected: str) -> None:
    """Vendor, German and combined names map to the expected label, with evidence."""
    label = classify_sequence([("description", description)], modality="MR")
    assert label.label == expected
    assert label.evidence
    assert label.label in SEQUENCE_LABELS


def test_tirm_needs_inversion_time() -> None:
    """'tirm' is FLAIR or STIR depending on TI and unknown without it."""
    texts = [("description", "t2_tirm_cor")]
    assert classify_sequence(texts, params=AcquisitionParams(ti_ms=2500)).label == "FLAIR"
    assert classify_sequence(texts, params=AcquisitionParams(ti_ms=160)).label == "STIR"
    assert classify_sequence(texts).label == "unknown"


def test_name_parameter_conflict_lowers_confidence() -> None:
    """A T1 name with clearly T2 parameters keeps the name but is low-confidence."""
    agree = classify_sequence(
        [("description", "t1_se_tra")], params=AcquisitionParams(tr_ms=500, te_ms=10)
    )
    clash = classify_sequence(
        [("description", "t1_se_tra")], params=AcquisitionParams(tr_ms=4000, te_ms=100)
    )
    assert (agree.label, agree.confidence) == ("T1", "high")
    assert (clash.label, clash.confidence) == ("T1", "low")
    assert "TE=100" in clash.evidence


def test_bids_suffix_wins_but_flags_contradicting_description() -> None:
    """The explicit suffix is kept; a description saying FLAIR makes it low-confidence."""
    label = classify_sequence(
        [("description", "t2_tirm_tra_dark-fluid")], modality="MR", bids_suffix="T2w"
    )
    assert (label.label, label.confidence) == ("T2", "low")
    assert "FLAIR" in label.evidence
    assert classify_sequence([], bids_suffix="T1w").confidence == "high"


def test_parameters_only_is_low_confidence() -> None:
    """Without any name, TR/TE give a label that is never better than low."""
    label = classify_sequence(
        [("description", "COUNTING")], params=AcquisitionParams(tr_ms=350, te_ms=14)
    )
    assert (label.label, label.confidence) == ("T1", "low")


def test_non_mr_modalities() -> None:
    """CT reports its kernel, scouts are localizers, radiographs are never scouts."""
    ct = classify_sequence(
        [("description", "AXIAL LG 3.0")], modality="CT", params=AcquisitionParams(kernel="Br59f")
    )
    assert ct.label == "CT"
    assert "Br59f" in ct.evidence
    assert classify_sequence([("description", "Topogram 1.0")], modality="CT").label == "localizer"
    survey = classify_sequence(
        [("description", "AP Skull"), ("protocol", "Metastatic Bone Survey")], modality="CR"
    )
    assert survey.label == "XR"


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("AX T1 FS 2MM +C", "yes"),
        ("t1 axial stealth-post", "yes"),
        ("t1_tse_ax_2mm_gad", "yes"),
        ("T1 SE tra KM", "yes"),
        ("T1WKS", "yes"),
        ("T1 CE cor", "yes"),
        ("Ax T1 Fs AddPost", "yes"),
        ("T1_TRA_STACK PRE", "no"),
        ("t1_se_tra nativ", "no"),
        ("T1 tra ohne KM", "no"),
        ("T1 without contrast", "no"),
        ("Sag T2 FRFSE", "unknown"),
        ("T1 posterior fossa", "unknown"),
        ("Pre Procedure", "unknown"),
    ],
)
def test_contrast_from_description(description: str, expected: str) -> None:
    """Keywords give yes/no; anything else stays unknown."""
    contrast, evidence = classify_contrast([("description", description)], modality="MR")
    assert contrast == expected
    assert evidence


def test_contrast_tag_and_entity() -> None:
    """The BIDS entity and a filled tag mean yes; a missing tag never means no."""
    assert classify_contrast([], ce_entity="gadolinium")[0] == "yes"
    assert classify_contrast([("description", "t1")], agent="Gadovist")[0] == "yes"
    assert classify_contrast([("description", "t1")], agent=None)[0] == "unknown"
    assert classify_contrast([("description", "t1")], agent="")[0] == "unknown"
    assert (
        classify_contrast([("description", "ep2d_perf pre")], sequence="perfusion")[0] == "unknown"
    )


# --------------------------------------------------------------------------- #
# Geometry and dates
# --------------------------------------------------------------------------- #


def test_plane_from_iop() -> None:
    """The dominant axis of the slice normal names the plane; steep tilts are oblique."""
    assert plane_from_iop(AXIAL).plane == "axial"
    assert plane_from_iop(CORONAL).plane == "coronal"
    assert plane_from_iop(SAGITTAL).plane == "sagittal"
    slight = plane_from_iop(_tilted(10.0))
    assert (slight.plane, slight.obliquity_deg) == ("axial", 10.0)
    steep = plane_from_iop(_tilted(40.0))
    assert (steep.plane, steep.obliquity_deg) == ("oblique", 40.0)
    assert "30" in steep.evidence
    assert plane_from_iop(None).plane == "unknown"
    assert plane_from_iop([1.0, 0.0]).plane == "unknown"


def test_plane_from_affine() -> None:
    """The thickest voxel axis is the slice direction; isotropic volumes have none."""
    assert plane_from_affine(np.diag([0.5, 0.5, 3.0, 1.0]), (64, 64, 20)).plane == "axial"
    assert plane_from_affine(np.diag([4.0, 0.5, 0.5, 1.0]), (20, 64, 64)).plane == "sagittal"
    assert plane_from_affine(np.diag([0.5, 5.0, 0.5, 1.0]), (64, 20, 64)).plane == "coronal"
    isotropic = plane_from_affine(np.diag([1.0, 1.0, 1.0, 1.0]), (64, 64, 64))
    assert (isotropic.plane, isotropic.is_3d) == ("unknown", True)
    assert isotropic.evidence == "3D isotropic, no orientation metadata"


@pytest.mark.parametrize(
    ("raw", "iso"),
    [
        ("20250901", "2025-09-01"),
        ("2025-09-01", "2025-09-01"),
        ("2025-09-01T13:21:0.530000", "2025-09-01"),
        ("20250901132100.530000", "2025-09-01"),
        ("01.09.2025", "2025-09-01"),
    ],
)
def test_parse_date_is_tolerant(raw: str, iso: str) -> None:
    """Malformed times do not matter; only the date part is read."""
    parsed, note = parse_date(raw)
    assert parsed is not None
    assert parsed.isoformat() == iso
    assert note == ""


@pytest.mark.parametrize("raw", ["1900-01-01", "1899-10-16T15:21:02", "19250101"])
def test_placeholder_dates_are_rejected(raw: str) -> None:
    """De-identification placeholders are not dates."""
    parsed, note = parse_date(raw)
    assert parsed is None
    assert "placeholder" in note


def test_unreadable_and_missing_dates() -> None:
    """Garbage gives a note, absence gives none; neither raises."""
    assert parse_date("***") == (None, "unreadable date '***'")
    assert parse_date("2025-13-45")[0] is None
    assert parse_date("n/a") == (None, "")
    assert parse_date(None) == (None, "")


# --------------------------------------------------------------------------- #
# DICOM
# --------------------------------------------------------------------------- #


def test_dicom_index(tmp_path: Path) -> None:
    """Series are grouped by UID; sessions are study dates; bad files are recorded."""
    build = build_series_index(_dicom_tree(tmp_path / "dicom"))
    frame = build.frame.set_index("series_description")
    assert list(build.frame.columns) == list(INDEX_COLUMNS)
    assert len(frame) == 7
    assert set(frame["input_kind"]) == {"dicom"}

    flair = frame.loc["t2_tirm_tra_dark-fluid"]
    assert flair["sequence"] == "FLAIR"
    assert flair["plane"] == "axial"
    assert flair["n_slices"] == 3
    assert flair["voxel_z_mm"] == 4.0  # measured from slice positions, not the 3 mm thickness
    assert flair["slice_thickness_mm"] == 3.0
    assert flair["is_3d"] is False
    assert frame.loc["t1_mprage_sag", "plane"] == "sagittal"
    assert frame.loc["t1_mprage_sag", "is_3d"] is True

    contrast = frame.loc["t1_se_tra KM"]
    assert contrast["contrast"] == "yes"
    assert "Gadovist" in contrast["contrast_evidence"]
    assert frame.loc["t2_tirm_tra_dark-fluid", "contrast"] == "unknown"

    oblique = frame.loc["t2_tse_obl"]
    assert (oblique["plane"], oblique["obliquity_deg"]) == ("oblique", 40.0)

    enhanced = frame.loc["3D T1 MPRAGE"]
    assert enhanced["plane"] == "coronal"
    assert "functional groups" in enhanced["plane_evidence"]
    assert enhanced["n_slices"] == 4
    assert enhanced["voxel_x_mm"] == 1.0

    assert bool(frame.loc["localizer", "is_localizer"])
    assert bool(frame.loc["T2 TSE cor MPR", "is_derived"])
    assert not bool(frame.loc["t1_mprage_sag", "is_derived"])

    p1 = _where(build.frame, "subject_id", "P1")
    assert _distinct(p1, "session_id") == ["2020-01-01", "2020-01-31"]
    second = _where(p1, "session_id", "2020-01-31")
    assert set(second["session_index"]) == {2}
    assert set(second["days_since_first_session"]) == {30}

    kinds = {problem.kind for problem in build.problems}
    assert {"unreadable_dicom", "empty_folder"} <= kinds


def test_dicom_placeholder_date_falls_back_to_study_uid(tmp_path: Path) -> None:
    """Without a usable date, sessions are told apart by StudyInstanceUID."""
    root = tmp_path / "d"
    _write_series(
        root / "a", patient="P1", study_date="19000101", description="T1", study_uid="1.2.1"
    )
    _write_series(
        root / "b", patient="P1", study_date="19000101", description="T2", study_uid="1.2.2"
    )
    frame = build_series_index(root).frame
    assert sorted(frame["session_id"]) == ["1.2.1", "1.2.2"]
    assert set(frame["session_date"]) == {""}
    assert bool(frame["days_since_first_session"].isna().all())
    assert frame["problems"].str.contains("placeholder date 1900-01-01 ignored").all()


def _set_orientation(path: Path, iop: list[float]) -> None:
    ds = pydicom.dcmread(path)
    ds.ImageOrientationPatient = iop
    ds.save_as(path, enforce_file_format=True)


def test_one_stray_instance_does_not_change_the_plane(tmp_path: Path) -> None:
    """A stack where nearly every instance shares a plane keeps it, with the tally."""
    root = tmp_path / "d"
    _write_series(root / "s", patient="P1", study_date="20200101", description="T2 ax", n=12)
    _set_orientation(root / "s" / "002.dcm", CORONAL)
    row = build_series_index(root).frame.iloc[0]
    assert row["plane"] == "axial"
    assert "92% of the instances share this plane (axial x11, coronal x1)" in row["plane_evidence"]
    assert "mixes several orientations" in row["problems"]


def test_multi_plane_localizer_is_mixed(tmp_path: Path) -> None:
    """A three-plane scout has no single plane; a vote would present a guess as fact."""
    root = tmp_path / "d"
    _write_series(root / "s", patient="P1", study_date="20200101", description="3-pl LOC", n=5)
    _set_orientation(root / "s" / "000.dcm", CORONAL)
    _set_orientation(root / "s" / "001.dcm", SAGITTAL)
    row = build_series_index(root).frame.iloc[0]
    assert bool(row["is_localizer"])
    assert (row["plane"], row["obliquity_deg"]) == ("mixed", "")
    assert row["plane_evidence"] == (
        "multi-plane localizer: instances are axial x3, coronal x1, sagittal x1"
    )


def test_series_without_dominant_plane_is_mixed(tmp_path: Path) -> None:
    """Half axial, half coronal images in one series are not called either."""
    root = tmp_path / "d"
    _write_series(root / "s", patient="P1", study_date="20200101", description="T2 tse", n=4)
    _set_orientation(root / "s" / "000.dcm", CORONAL)
    _set_orientation(root / "s" / "001.dcm", CORONAL)
    row = build_series_index(root).frame.iloc[0]
    assert row["plane"] == "mixed"
    assert "no plane holds 90%" in row["plane_evidence"]


def test_angulated_stacks_stay_one_plane(tmp_path: Path) -> None:
    """Disc-parallel axial stacks tilted beyond 30 degrees are still an axial series."""
    root = tmp_path / "d"
    _write_series(root / "s", patient="P1", study_date="20200101", description="T2 AX LSP", n=6)
    _set_orientation(root / "s" / "005.dcm", _tilted(35.0))
    row = build_series_index(root).frame.iloc[0]
    assert row["plane"] == "axial"
    assert "angulated stacks: 1 of 6 instances" in row["plane_evidence"]


def test_object_kind_separates_masks_and_reports_from_images(tmp_path: Path) -> None:
    """SEG objects are masks, structured reports are non-image, reformats are images."""
    root = tmp_path / "d"
    _write_series(
        root / "img",
        description="T1 cor MPR",
        iop=CORONAL,
        patient="P1",
        study_date="20200101",
        ImageType=["DERIVED", "SECONDARY", "MPR"],
    )
    day = "20200101"
    _write_series(
        root / "seg",
        patient="P1",
        study_date=day,
        description="AI segmentation",
        n=1,
        Modality="SEG",
    )
    _write_series(
        root / "sr", patient="P1", study_date=day, description="Dose Report", n=1, Modality="SR"
    )
    _write_series(root / "shot", patient="P1", study_date=day, description="Screen Save", n=1)
    frame = build_series_index(root).frame.set_index("series_description")
    assert frame["object_kind"].to_dict() == {
        "T1 cor MPR": "image",
        "AI segmentation": "mask",
        "Dose Report": "non_image",
        "Screen Save": "non_image",
    }
    assert bool(frame.loc["T1 cor MPR", "is_derived"])
    assert frame.loc["AI segmentation", "sequence"] == "segmentation"

    out = tmp_path / "work"
    index_dataset(root, out)
    default = select_series(out, {}, output_dir=out)
    assert default["n_selected_series"] == 1
    assert (default["n_selected_derived"], default["n_masks_held_back"]) == (1, 3)
    assert "of which 1 are derived" in default["summary"]
    assert "3 matching masks / non-image objects held back" in default["summary"]
    everything = select_series(out, {"include_masks": True}, output_dir=out)
    assert everything["n_selected_series"] == 4
    originals = select_series(out, {"exclude_derived": True}, output_dir=out)
    assert originals["n_selected_series"] == 0


# --------------------------------------------------------------------------- #
# NIfTI / BIDS
# --------------------------------------------------------------------------- #


def test_bids_index(tmp_path: Path) -> None:
    """Entities, sidecars and tables are combined; odd content is flagged, not fatal."""
    build = build_series_index(_bids_tree(tmp_path / "bids"))
    frame = build.frame
    assert set(frame["dataset"]) == {"Toy BIDS"}
    assert frame["subject_id"].nunique() == 3
    assert set(frame["input_kind"]) == {"bids"}
    by_name = _by_file_name(frame)

    t1 = by_name.loc["sub-01_ses-02_ce-gd_T1w.nii.gz"]
    assert t1["sequence"] == "T1"
    assert t1["contrast"] == "yes"
    assert "ce-gd" in t1["contrast_evidence"]
    assert t1["plane"] == "coronal"
    assert "sidecar" in t1["plane_evidence"]
    assert (t1["tr_ms"], t1["te_ms"]) == (500.0, 10.0)
    assert t1["is_3d"] is False
    assert (t1["sex"], t1["age_at_scan"]) == ("F", 41.0)
    assert (t1["session_date"], t1["session_index"]) == ("2025-12-10", 2)
    assert t1["days_since_first_session"] == 100
    # The malformed timestamp of ses-01 (unpadded seconds) still gives a date.
    assert by_name.loc["sub-01_ses-01_FLAIR.nii.gz", "session_date"] == "2025-09-01"

    mislabelled = by_name.loc["sub-02_ses-01_T2w.nii.gz"]
    assert (mislabelled["sequence"], mislabelled["sequence_confidence"]) == ("T2", "low")
    assert mislabelled["plane"] == "axial"  # from the affine: 5 mm slices
    assert mislabelled["session_date"] == "2024-02-02"

    bare = by_name.loc["sub-02_ses-01_T1w.nii.gz"]
    assert (bare["plane"], bare["is_3d"]) == ("unknown", True)
    assert bare["plane_evidence"] == "3D isotropic, no orientation metadata"
    assert "no JSON sidecar" in bare["problems"]
    assert bare["session_date"] == "2024-02-02"  # the session's date, from its other series

    mask = by_name.loc["lesion_mask.nii.gz"]
    assert (mask["subject_id"], mask["session_id"]) == ("sub-02", "ses-01")
    assert mask["sequence"] == "segmentation"
    assert bool(mask["is_derived"])
    assert "non-BIDS folder" in mask["problems"]

    bold = by_name.loc["sub-03_ses-01_task-rest_bold.nii.gz"]
    assert bold["sequence"] == "bold"
    assert bold["session_date"] == ""
    assert "placeholder date 1900-01-01 ignored" in bold["problems"]
    assert "4D file with 5 volumes" in bold["problems"]
    # No dates for sub-03, so its sessions are ordered by label.
    assert by_name.loc["sub-03_ses-02_T1w.nii.gz", "session_index"] == 2

    kinds = {problem.kind for problem in build.problems}
    assert {"empty_folder", "sidecar_without_image"} <= kinds


def test_plain_folders(tmp_path: Path) -> None:
    """Subject from the folder, sequence and contrast from file-name tokens."""
    root = tmp_path / "raw"
    for patient in ("patient01", "patient02"):
        for name in ("FLAIR", "T1W", "T1WKS", "T2W", "consensus_gt"):
            _write_nifti(root / patient / f"{name}.nii.gz", zooms=(0.5, 0.5, 3.0))
    frame = build_series_index(root).frame
    assert frame["subject_id"].nunique() == 2
    assert set(frame["input_kind"]) == {"nifti"}
    assert set(frame["session_id"]) == {"1"}
    by_name = _by_file_name(_where(frame, "subject_id", "patient01"))
    assert by_name.loc["FLAIR.nii.gz", "sequence"] == "FLAIR"
    assert by_name.loc["T1W.nii.gz", "contrast"] == "unknown"
    assert (by_name.loc["T1WKS.nii.gz", "sequence"], by_name.loc["T1WKS.nii.gz", "contrast"]) == (
        "T1",
        "yes",
    )
    assert by_name.loc["consensus_gt.nii.gz", "sequence"] == "segmentation"
    assert bool(by_name.loc["consensus_gt.nii.gz", "is_derived"])
    assert by_name.loc["FLAIR.nii.gz", "plane"] == "axial"


def test_timepoint_folders_and_tokens(tmp_path: Path) -> None:
    """``P1/T1/P1_T1_FLAIR`` is timepoint T1, sequence FLAIR; ``study2_`` is a session."""
    root = tmp_path / "raw"
    for timepoint in ("T1", "T2"):
        for sequence in ("FLAIR", "T1", "T2", "MASK"):
            _write_nifti(root / "a" / "P1" / timepoint / f"P1_{timepoint}_{sequence}.nii.gz")
    for study in ("study1", "study2"):
        _write_nifti(root / "b" / "patient01" / f"{study}_T1W.nii.gz")
    _write_nifti(root / "b" / "patient01" / "gt.nii.gz")
    frame = build_series_index(root).frame
    assert _distinct(frame, "collection") == ["a", "b"]
    p1 = _where(frame, "subject_id", "a/P1")
    assert _distinct(p1, "session_id") == ["T1", "T2"]
    assert _distinct(_where(p1, "session_id", "T1"), "sequence") == [
        "FLAIR",
        "T1",
        "T2",
        "segmentation",
    ]
    other = _where(frame, "subject_id", "b/patient01")
    assert _distinct(other, "session_id") == ["", "study1", "study2"]
    unassigned = _where(other, "session_id", "").iloc[0]
    assert unassigned["sequence"] == "segmentation"
    assert "not assigned to a session" in unassigned["problems"]


def test_same_subject_name_in_two_branches_stays_apart(tmp_path: Path) -> None:
    """``x/patient01`` and ``y/patient01`` are different people."""
    root = tmp_path / "raw"
    _write_nifti(root / "cross" / "patient01" / "T1.nii.gz")
    _write_nifti(root / "long" / "patient01" / "T1.nii.gz")
    frame = build_series_index(root).frame
    assert sorted(frame["subject_id"]) == ["cross/patient01", "long/patient01"]


def test_unreadable_nifti_is_recorded(tmp_path: Path) -> None:
    """A truncated file gives a row with a problem, not an exception."""
    root = tmp_path / "raw"
    (root / "p1").mkdir(parents=True)
    (root / "p1" / "T1.nii.gz").write_bytes(b"not gzip")
    build = build_series_index(root)
    assert len(build.frame) == 1
    assert build.frame.iloc[0]["sequence"] == "T1"
    assert build.frame.iloc[0]["plane"] == "unknown"
    assert "could not be read" in build.frame.iloc[0]["problems"]
    assert [problem.kind for problem in build.problems] == ["unreadable_nifti"]


def test_empty_folder_gives_an_empty_index(tmp_path: Path) -> None:
    """No images is a valid, empty result."""
    (tmp_path / "nothing" / "sub").mkdir(parents=True)
    result = index_dataset(tmp_path / "nothing", tmp_path / "out")
    assert result["n_series"] == 0
    assert "No DICOM or NIfTI image was found" in result["_render"]
    with pytest.raises(NotADirectoryError):
        index_dataset(tmp_path / "missing", tmp_path / "out")


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


def test_index_dataset_writes_into_dot_medmcp_by_default(tmp_path: Path) -> None:
    """Default output is <dataset>/.medmcp/, which a re-index must not walk into."""
    root = _bids_tree(tmp_path / "bids")
    first = index_dataset(root)
    out = root / ".medmcp"
    assert Path(first["index_path"]) == out / "series_index.csv"
    assert (out / "index_problems.csv").is_file()
    summary = json.loads((out / "dataset_summary.json").read_text())
    for key in (
        "schema_version",
        "tool_version",
        "created",
        "dataset_dir",
        "index_path",
        "newest_mtime",
        "n_subjects",
        "n_sessions",
        "n_series",
        "sequences",
        "planes",
        "contrast",
        "date_coverage",
        "n_unknown_sequence",
        "n_low_confidence_sequence",
        "n_problems",
        "object_kinds",
        "collections",
        "collections_note",
        "n_tables",
        "tables",
        "tables_path",
    ):
        assert key in summary
    assert summary["schema_version"] == 2
    assert summary["object_kinds"] == {"image": 8, "mask": 1}
    assert (summary["collections"], summary["n_tables"]) == ({}, 0)
    assert summary["n_subjects"] == first["n_subjects"] == 3
    assert summary["date_coverage"] == "3 sessions with a usable date / 5 sessions"
    assert summary["sequences"] == {"T1": 4, "FLAIR": 2, "T2": 1, "segmentation": 1, "bold": 1}
    assert summary["n_low_confidence_sequence"] == 1

    again = index_dataset(root)
    assert again["n_series"] == first["n_series"] == 9
    assert again["n_files_seen"] == first["n_files_seen"]
    assert again["newest_mtime"] == first["newest_mtime"]

    on_disk = load_index(root)  # the dataset folder is accepted in place of the index path
    assert list(on_disk.columns) == list(INDEX_COLUMNS)
    assert len(on_disk) == 9


def test_summarize_dataset_intervals_and_requirements(tmp_path: Path) -> None:
    """Intervals come from pandas; missing dates and missing sequences are stated."""
    root = _bids_tree(tmp_path / "bids")
    index_dataset(root)
    result = summarize_dataset(root, require=["FLAIR", "T1+contrast"])
    assert (result["n_subjects"], result["n_sessions"]) == (3, 5)
    assert result["intervals_available"] is True
    assert result.get("interval_days_all_consecutive") == {
        "n": 1,
        "mean": 100.0,
        "median": 100.0,
        "min": 100.0,
        "max": 100.0,
    }
    assert result["interval_days_first_to_second"] == result["interval_days_all_consecutive"]
    assert list(result["interval_days_by_session_pair"] or {}) == ["session 1 -> 2"]
    assert result["dates"] == {
        "sessions_total": 5,
        "sessions_with_date": 3,
        "sessions_without_date": 2,
        "subjects_total": 3,
        "subjects_with_interval": 1,
        "n_intervals": 1,
        "note": (
            "2 of 5 sessions have no date in their metadata and are left out of the "
            "intervals: sub-03 ses-01, sub-03 ses-02."
        ),
        "tables_that_may_hold_dates": [],
    }
    assert str(result["dates"]["note"]) in result["_render"]
    assert result["intervals_table_markdown"].splitlines() == [
        "| subject_id | from_session | to_session | from_date | to_date | interval_days |",
        "|---|---|---|---|---|---|",
        "| sub-01 | ses-01 | ses-02 | 2025-09-01 | 2025-12-10 | 100 |",
    ]
    assert "| sub-02 | ses-01 | 2024-02-02 |" in result["availability_table_markdown"]
    undated = pd.read_csv(result["sessions_without_date_path"])
    assert undated["session_id"].tolist() == ["ses-01", "ses-02"]
    assert "2 of 5 sessions have no usable date" in result["interval_note"]
    intervals = pd.read_csv(result["intervals_path"])
    assert intervals.to_dict("records") == [
        {
            "subject_id": "sub-01",
            "from_session": "ses-01",
            "to_session": "ses-02",
            "from_session_index": 1,
            "to_session_index": 2,
            "from_date": "2025-09-01",
            "to_date": "2025-12-10",
            "interval_days": 100,
        }
    ]
    assert result.get("required") == ["FLAIR", "T1+contrast"]
    assert result.get("n_sessions_with_all_required") == 2
    assert result.get("n_subjects_with_all_required_in_one_session") == 1
    assert result.get("n_subjects_without_a_complete_session") == 2
    missing = pd.read_csv(str(result["missing_path"]))
    assert set(missing["subject_id"]) == {"sub-02", "sub-03"}
    availability = pd.read_csv(result["availability_path"])
    first = _where(_where(availability, "subject_id", "sub-01"), "session_id", "ses-01").iloc[0]
    assert (int(first["T1+contrast"]), int(first["FLAIR"])) == (1, 1)
    assert Path(result["sessions_path"]).parent == root / ".medmcp"


def test_summarize_says_when_there_are_no_dates(tmp_path: Path) -> None:
    """Placeholder-only datasets get an explicit statement, not an interval."""
    root = tmp_path / "bids"
    for session in ("ses-01", "ses-02"):
        _write_nifti(root / "sub-01" / session / "anat" / f"sub-01_{session}_T1w.nii.gz")
        (root / "sub-01" / session / f"sub-01_{session}_scans.tsv").write_text(
            f"filename\tacq_time\nanat/sub-01_{session}_T1w.nii.gz\t1900-01-01T00:00:00\n"
        )
    out = tmp_path / "work"
    index_dataset(root, out)
    result = summarize_dataset(out / "series_index.csv", output_dir=out)
    assert result["intervals_available"] is False
    assert result["interval_days_all_consecutive"] is None
    assert result["interval_days_first_to_second"] is None
    assert result["intervals_table_markdown"] == ""
    assert str(result["dates"]["note"]).startswith("No dates in the image metadata (2 sessions")
    assert "No dates in the image metadata" in result["_render"]
    assert "0 of 2 sessions have a usable date" in result["interval_note"]
    assert "placeholder" in result["interval_note"]
    assert "clinical table" in result["interval_note"]
    assert pd.read_csv(result["intervals_path"]).empty


def test_select_series_flow_and_defaults(tmp_path: Path) -> None:
    """Each criterion is a counted step; localizers and derived are off by default."""
    root = _dicom_tree(tmp_path / "dicom")
    out = tmp_path / "work"
    index_dataset(root, out)

    coronal = select_series(out, {"plane": ["coronal"]}, output_dir=out)
    # The enhanced T1 and the coronal reformat (MPR): reformats are selected by default.
    assert coronal["n_selected_series"] == 2
    assert coronal["n_selected_derived"] == 1
    assert coronal["n_localizers_held_back"] == 0
    assert coronal["summary"] == (
        "2 series selected from 1 subjects (1 sessions), of which 1 are derived "
        "(reformatted or vendor-processed) images."
    )
    assert coronal["summary"] in coronal["_render"]
    steps = {step["criterion"]: step for step in coronal["flow"]}
    assert steps["all series in the index"]["series_left"] == 7
    assert steps["exclude localizers and calibration scans"]["series_removed"] == 1
    assert steps["plane in ['coronal']"]["series_left"] == 2
    manifest = pd.read_csv(coronal["selection_path"])
    assert list(manifest.columns) == list(INDEX_COLUMNS)
    assert sorted(manifest["series_description"]) == ["3D T1 MPRAGE", "T2 TSE cor MPR"]
    assert sorted(manifest["is_derived"]) == [False, True]
    assert "| T2 TSE cor MPR |" in coronal["selected_table_markdown"]
    assert json.loads(Path(coronal["criteria_path"]).read_text())["criteria"] == {
        "plane": ["coronal"]
    }

    originals = select_series(
        out, {"plane": ["coronal"], "exclude_derived": True}, output_dir=out, name="cor orig"
    )
    assert originals["n_selected_series"] == 1
    assert Path(originals["selection_path"]).name == "cor_orig_series.csv"

    axial = select_series(out, {"plane": ["axial"]}, output_dir=out)
    assert axial["n_localizers_held_back"] == 1
    assert "1 matching localizers held back" in axial["summary"]
    with_scouts = select_series(
        out, {"plane": ["axial"], "include_localizers": True}, output_dir=out
    )
    assert with_scouts["n_selected_series"] == axial["n_selected_series"] + 1


def test_select_series_unknown_policy(tmp_path: Path) -> None:
    """Unknown values are excluded and counted, or included on request."""
    root = _dicom_tree(tmp_path / "dicom")
    out = tmp_path / "work"
    index_dataset(root, out)
    strict = select_series(out, {"sequence": ["T1"], "contrast": "yes"}, output_dir=out)
    assert strict["n_selected_series"] == 1
    assert strict["dropped_as_unknown"] == {"contrast": 2}
    lenient = select_series(
        out,
        {"sequence": ["T1"], "contrast": "yes", "unknown_policy": {"contrast": "include"}},
        output_dir=out,
    )
    assert lenient["n_selected_series"] == 3
    assert lenient["dropped_as_unknown"] == {}
    is_3d = select_series(out, {"is_3d": True}, output_dir=out)
    assert "| t1_mprage_sag |" in is_3d["selected_table_markdown"]
    assert is_3d["dropped_as_unknown"]["is_3d"] >= 1
    thin = select_series(out, {"max_slice_thickness_mm": 1.5}, output_dir=out)
    assert thin["n_selected_series"] == 1


def test_select_series_require_in_session(tmp_path: Path) -> None:
    """Co-occurrence is judged per session, across all its eligible series."""
    root = _bids_tree(tmp_path / "bids")
    index_dataset(root)
    both = select_series(root, {"require_in_session": ["T1+contrast", "FLAIR"]})
    assert both["selected_subjects"] == ["sub-01"]
    assert (both["n_selected_sessions"], both["n_selected_series"]) == (2, 4)
    only_t1 = select_series(
        root, {"sequence": ["T1"], "require_in_session": ["T1+contrast", "FLAIR"]}
    )
    assert only_t1["n_selected_series"] == 2
    first = select_series(root, {"session_index": [1], "sequence": ["T1"]})
    assert first["n_selected_subjects"] == 2
    # sub-02 has a T1 with unknown contrast next to a (low-confidence) T2.
    t2 = select_series(root, {"require_in_session": ["T1+contrast", "T2"]})
    assert t2["n_selected_series"] == 0
    assert t2["n_sessions_if_unknown_contrast_counted"] == 1


def test_select_series_errors_name_valid_values(tmp_path: Path) -> None:
    """Invalid criteria fail with the list of valid values."""
    root = _bids_tree(tmp_path / "bids")
    index_dataset(root)
    with pytest.raises(ValueError, match="axial, coronal, sagittal, oblique, mixed"):
        select_series(root, {"plane": ["frontal"]})  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Valid sequences: T1, T2, FLAIR"):
        select_series(root, {"require_in_session": ["T3"]})
    with pytest.raises(ValueError, match="Valid criteria: sequence, contrast, plane"):
        select_series(root, {"orientation": "coronal"})  # type: ignore[typeddict-unknown-key]
    with pytest.raises(ValueError, match="exclude, include"):
        select_series(root, {"unknown_policy": {"plane": "ask"}})  # type: ignore[dict-item]


def test_missing_index_names_the_tool(tmp_path: Path) -> None:
    """Asking for a summary before indexing says which tool to run."""
    (tmp_path / "data").mkdir()
    with pytest.raises(FileNotFoundError, match="index_dataset"):
        summarize_dataset(tmp_path / "data")
    with pytest.raises(FileNotFoundError, match="index_dataset"):
        select_series(tmp_path / "data", {"plane": ["axial"]})


def test_sequence_literal_matches_engine_vocabulary() -> None:
    """The tool schema's enum and the engine's label list cannot drift apart."""
    assert get_args(SequenceName) == SEQUENCE_LABELS


def test_tools_are_registered_with_annotations() -> None:
    """The three tools are exposed, non-destructive, idempotent and closed-world."""
    from medmcp_cohort.server import mcp

    tools = {tool.name: tool for tool in mcp._tool_manager.list_tools()}  # pyright: ignore[reportPrivateUsage]  # no public sync accessor
    for name in ("index_dataset", "summarize_dataset", "select_series"):
        annotations = tools[name].annotations
        assert annotations is not None
        assert annotations.destructiveHint is False
        assert annotations.idempotentHint is True
        assert annotations.openWorldHint is False
        assert tools[name].description.startswith("Use this when")
    schema = tools["select_series"].parameters
    assert "coronal" in json.dumps(schema)
    assert "FLAIR" in json.dumps(schema)


# --------------------------------------------------------------------------- #
# Collections, clinical tables, MCP layer
# --------------------------------------------------------------------------- #


def _two_collections(root: Path) -> Path:
    """A folder like open_ms_data: a cross-sectional and a longitudinal branch."""
    for patient in ("patient01", "patient02", "patient03"):
        _write_nifti(root / "cross_sectional" / "raw" / patient / "FLAIR.nii.gz")
    for patient in ("patient01", "patient02"):
        for study in ("study1", "study2"):
            _write_nifti(root / "longitudinal" / "raw" / patient / f"{study}_FLAIR.nii.gz")
    (root / "longitudinal" / "patient_info.csv").write_text(
        "patient_id;sex;days_between_studies;age\n1;F;312;41,5\n2;M;340;38,0\n"
    )
    (root / "cross_sectional" / "patient_info.csv").write_text(
        "patient_id,age,sex,edss\n1,41,F,2.0\n2,38,M,1.5\n3,29,F,0\n"
    )
    return root


def test_collections_are_reported_and_subjects_kept_apart(tmp_path: Path) -> None:
    """Totals across branches are flagged; equally named subjects are not merged."""
    root = _two_collections(tmp_path / "data")
    result = index_dataset(root)
    assert result["n_subjects"] == 5  # not 3: patient01 exists in both branches
    assert result["collections"] == {
        "cross_sectional/raw": {
            "n_subjects": 3,
            "n_sessions": 3,
            "n_series": 3,
            "max_sessions_per_subject": 1,
        },
        "longitudinal/raw": {
            "n_subjects": 2,
            "n_sessions": 4,
            "n_series": 4,
            "max_sessions_per_subject": 2,
        },
    }
    assert result["collections_note"].startswith("This folder holds 2 separate collections")
    assert "totals across them are rarely what is asked" in result["collections_note"]
    assert result["collections_note"] in result["_render"]
    frame = load_index(root)
    assert "longitudinal/raw/patient01" in set(frame["subject_id"])
    assert "cross_sectional/raw/patient01" in set(frame["subject_id"])

    whole = summarize_dataset(root)
    assert whole["n_subjects"] == 5
    assert "totals across them" in whole["collections_note"]
    cross = summarize_dataset(root, collection="cross_sectional")
    assert (cross["n_subjects"], cross["n_sessions"]) == (3, 3)
    assert cross["sessions_per_subject"] == {"1 session(s)": 3}
    assert cross["collection"] == "cross_sectional"
    longitudinal = summarize_dataset(root, collection="longitudinal/raw")
    assert (longitudinal["n_subjects"], longitudinal["n_sessions"]) == (2, 4)
    picked = select_series(root, {"collection": "longitudinal", "session_index": [1]})
    assert picked["n_selected_series"] == 2
    with pytest.raises(
        ValueError, match="Valid collections: cross_sectional/raw, longitudinal/raw"
    ):
        summarize_dataset(root, collection="pilot")


def test_single_branch_and_derivatives_are_not_collections(tmp_path: Path) -> None:
    """One branch gives no collection; a BIDS derivatives tree is the same people."""
    root = tmp_path / "bids"
    _write_nifti(root / "sub-01" / "anat" / "sub-01_T1w.nii.gz")
    _write_nifti(root / "derivatives" / "pipe" / "sub-01" / "anat" / "sub-01_desc-brain_T1w.nii.gz")
    result = index_dataset(root)
    assert result["collections"] == {}
    assert result["collections_note"] == ""
    assert (result["n_subjects"], result["n_series"]) == (1, 2)
    frame = load_index(root)
    assert set(frame["collection"]) == {""}
    with pytest.raises(ValueError, match="single collection"):
        summarize_dataset(root, collection="derivatives")


def test_clinical_tables_are_listed_and_pointed_at(tmp_path: Path) -> None:
    """Tables are inventoried from their header; without image dates they are named."""
    root = _two_collections(tmp_path / "data")
    result = index_dataset(root)
    assert result["n_tables"] == 2
    by_path = {table["path"]: table for table in result["tables"]}
    info = by_path["longitudinal/patient_info.csv"]
    assert info["n_rows"] == 2
    assert info["subject_columns"] == ["patient_id"]
    assert info["time_columns"] == ["days_between_studies", "age"]
    listed = pd.read_csv(str(result["tables_path"]), keep_default_na=False)
    row = listed[listed["path"] == "longitudinal/patient_info.csv"].iloc[0]
    assert row["delimiter"] == ";"
    assert row["columns"] == "patient_id; sex; days_between_studies; age"

    summary = summarize_dataset(root, collection="longitudinal")
    assert summary["intervals_available"] is False
    note = str(summary["dates"]["note"])
    assert note.startswith("No dates in the image metadata (4 sessions, none with a date).")
    assert "longitudinal/patient_info.csv (columns: days_between_studies, age)" in note
    assert "describe_table" in note
    assert "Nothing was computed from these tables" in note
    assert "cross_sectional/patient_info.csv" not in note
    assert summary["dates"]["tables_that_may_hold_dates"] == ["longitudinal/patient_info.csv"]
    assert note in summary["_render"]
    assert summary["interval_days_all_consecutive"] is None  # nothing computed from the table


def test_table_inventory_header_shapes(tmp_path: Path) -> None:
    """Title rows, two-row headers, German names and BIDS tables are handled."""
    from openpyxl import Workbook

    from medmcp_cohort.engine.table_inventory import (
        describe_table,
        is_inventory_candidate,
    )

    titled = tmp_path / "klinik.csv"
    titled.write_text("Studie XY;;\nPatID;Untersuchungsdatum;Tage seit Baseline\n1;01.02.2020;0\n")
    info = describe_table(titled, tmp_path)
    assert info.columns == ["PatID", "Untersuchungsdatum", "Tage seit Baseline"]
    assert info.date_columns == ["Untersuchungsdatum"]
    assert info.time_columns == ["Tage seit Baseline"]
    assert info.n_rows == 1
    assert "title row" in info.note

    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append(["ID", "Visit 1", None, "Visit 2", None])
    sheet.append([None, "Date", "EDSS", "Date", "EDSS"])
    sheet.append([1, "2020-01-01", 2.0, "2021-01-01", 2.5])
    workbook.save(tmp_path / "visits.xlsx")
    info = describe_table(tmp_path / "visits.xlsx", tmp_path)
    assert info.header_rows == 2
    assert info.columns == ["ID", "Visit 1 Date", "Visit 1 EDSS", "Visit 2 Date", "Visit 2 EDSS"]
    assert info.date_columns == ["Visit 1 Date", "Visit 2 Date"]
    assert info.subject_columns == ["ID"]

    (tmp_path / "broken.xlsx").write_bytes(b"not a workbook")
    assert "could not be read" in describe_table(tmp_path / "broken.xlsx", tmp_path).note
    assert not is_inventory_candidate(tmp_path / "participants.tsv")
    assert not is_inventory_candidate(tmp_path / "sub-01_ses-01_scans.tsv")
    assert is_inventory_candidate(tmp_path / "clinical.tsv")


async def test_tools_validate_over_mcp_without_optional_arguments(tmp_path: Path) -> None:
    """Called through FastMCP with only the required arguments, every result validates.

    The first rehearsal failed exactly here: summarize_dataset without ``require``
    returned a result the output schema rejected, so the model retried four times.
    """
    from medmcp_cohort.server import mcp

    root = _bids_tree(tmp_path / "bids")

    async def call(name: str, **arguments: object) -> dict[str, object]:
        content, structured = cast(
            "tuple[list[object], dict[str, object]]", await mcp.call_tool(name, arguments)
        )
        text = json.loads(cast("str", getattr(content[0], "text", "{}")))
        assert "_render" in text
        return structured

    indexed = await call("index_dataset", dataset_dir=str(root))
    assert indexed["n_series"] == 9
    summary = await call("summarize_dataset", index_path=str(root))
    assert summary["required"] is None
    assert summary["missing_path"] is None
    with_requirement = await call("summarize_dataset", index_path=str(root), require=["FLAIR"])
    assert with_requirement["required"] == ["FLAIR"]
    selected = await call("select_series", index_path=str(root), criteria={})
    assert selected["n_selected_series"] == 8
    assert selected["n_masks_held_back"] == 1
