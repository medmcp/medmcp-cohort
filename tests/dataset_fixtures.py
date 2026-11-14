"""Synthetic DICOM, NIfTI and BIDS trees shared by the dataset tests (no downloads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import pandas as pd
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid

AXIAL = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
CORONAL = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
SAGITTAL = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]
MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
ENHANCED_MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4.1"


def where(frame: pd.DataFrame, column: str, value: str) -> pd.DataFrame:
    """Rows of *frame* whose *column* equals *value*."""
    return cast("pd.DataFrame", frame[frame[column] == value])


def distinct(frame: pd.DataFrame, column: str) -> list[str]:
    """Sorted distinct values of a column."""
    return sorted({str(value) for value in frame[column]})


def by_file_name(frame: pd.DataFrame) -> pd.DataFrame:
    """Index *frame* by the file name of each row's path."""
    return frame.set_index(pd.Index([Path(str(path)).name for path in frame["path"]]))


def tilted(degrees: float) -> list[float]:
    """Axial orientation tilted about the left-right axis by *degrees*."""
    angle = np.radians(degrees)
    return [1.0, 0.0, 0.0, 0.0, float(np.cos(angle)), float(np.sin(angle))]


def base_dataset(sop_class: str, **tags: object) -> Dataset:
    """A minimal DICOM dataset of *sop_class* with 2x2 pixels and the given tags."""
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


def write_series(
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
        ds = base_dataset(
            MR_STORAGE,
            PatientID=patient,
            StudyDate=study_date,
            StudyInstanceUID=study_uid or f"1.2.3.{patient[-1]}.{study_date or 0}",
            SeriesInstanceUID=series_uid,
            SeriesDescription=description,
            InstanceNumber=i + 1,
            ImageOrientationPatient=orientation,
            ImagePositionPatient=[float(v) for v in normal * 4.0 * i],
            **{"PixelSpacing": [0.5, 0.5], "SliceThickness": 3.0, **tags},
        )
        ds.PixelData = np.zeros((2, 2), dtype=np.uint16).tobytes()
        ds.save_as(folder / f"{i:03d}.dcm", enforce_file_format=True)
    return series_uid


def write_enhanced(
    path: Path,
    *,
    patient: str,
    study_date: str,
    iop: list[float],
    frame_z: list[float] | None = None,
    series_uid: str | None = None,
    description: str = "3D T1 MPRAGE",
) -> None:
    """Write an enhanced multi-frame MR file with orientation in the shared groups.

    Without *frame_z* the file has 4 frames and no per-frame groups; with it, one
    frame per value, each with its ImagePositionPatient (z) in the per-frame
    functional groups.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = 4 if frame_z is None else len(frame_z)
    ds = base_dataset(
        ENHANCED_MR_STORAGE,
        PatientID=patient,
        StudyDate=study_date,
        StudyInstanceUID="1.2.3.9",
        SeriesInstanceUID=series_uid or generate_uid(),
        SeriesDescription=description,
        NumberOfFrames=n_frames,
    )
    if frame_z is not None:
        items: list[Dataset] = []
        for z in frame_z:
            position = Dataset()
            position.ImagePositionPatient = [0.0, 0.0, z]
            item = Dataset()
            item.PlanePositionSequence = Sequence([position])
            items.append(item)
        ds.PerFrameFunctionalGroupsSequence = Sequence(items)
    orientation = Dataset()
    orientation.ImageOrientationPatient = iop
    measures = Dataset()
    measures.PixelSpacing = [1.0, 1.0]
    measures.SliceThickness = 1.0
    shared = Dataset()
    shared.PlaneOrientationSequence = Sequence([orientation])
    shared.PixelMeasuresSequence = Sequence([measures])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    ds.PixelData = np.zeros((n_frames, 2, 2), dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)


def write_nifti(
    path: Path,
    *,
    zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
    shape: tuple[int, ...] = (4, 4, 4),
    sidecar: dict[str, object] | None = None,
) -> None:
    """Write a zero NIfTI with the given voxel size, plus an optional JSON sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([*zooms, 1.0])
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine), str(path))
    if sidecar is not None:
        path.with_name(path.name.replace(".nii.gz", ".json")).write_text(json.dumps(sidecar))


def dicom_tree(root: Path) -> Path:
    """Two patients; P1 has two study dates 30 days apart."""
    write_series(
        root / "P1" / "s1" / "t1",
        patient="P1",
        study_date="20200101",
        description="t1_mprage_sag",
        iop=SAGITTAL,
        RepetitionTime=2000,
        EchoTime=3,
        MRAcquisitionType="3D",
    )
    write_series(
        root / "P1" / "s1" / "flair",
        patient="P1",
        study_date="20200101",
        description="t2_tirm_tra_dark-fluid",
        RepetitionTime=9000,
        EchoTime=90,
        InversionTime=2500,
        MRAcquisitionType="2D",
    )
    write_series(
        root / "P1" / "s2" / "t1km",
        patient="P1",
        study_date="20200131",
        description="t1_se_tra KM",
        RepetitionTime=500,
        EchoTime=10,
        ContrastBolusAgent="Gadovist",
    )
    write_series(
        root / "P1" / "s2" / "oblique",
        patient="P1",
        study_date="20200131",
        description="t2_tse_obl",
        iop=tilted(40.0),
        RepetitionTime=4000,
        EchoTime=100,
    )
    write_series(
        root / "P2" / "s1" / "loc",
        patient="P2",
        study_date="20210505",
        description="localizer",
        n=1,
        ImageType=["ORIGINAL", "PRIMARY", "LOCALIZER"],
    )
    write_series(
        root / "P2" / "s1" / "cor",
        patient="P2",
        study_date="20210505",
        description="T2 TSE cor MPR",
        iop=CORONAL,
        ImageType=["DERIVED", "SECONDARY", "MPR"],
        RepetitionTime=4000,
        EchoTime=100,
    )
    write_enhanced(
        root / "P2" / "s1" / "enh" / "enh.dcm", patient="P2", study_date="20210505", iop=CORONAL
    )
    (root / "P2" / "s1" / "broken").mkdir(parents=True)
    (root / "P2" / "s1" / "broken" / "bad.dcm").write_bytes(b"this is not DICOM at all")
    (root / "P2" / "empty").mkdir()
    return root


def bids_tree(root: Path) -> Path:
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
        write_nifti(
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
        write_nifti(
            anat / f"sub-01_{session}_FLAIR.nii.gz",
            sidecar={"AcquisitionDateTime": when, "RepetitionTime": 9.0, "EchoTime": 0.09},
        )
    # A FLAIR mislabelled as T2w: the description contradicts the suffix.
    write_nifti(
        root / "sub-02" / "ses-01" / "anat" / "sub-02_ses-01_T2w.nii.gz",
        zooms=(1.0, 1.0, 5.0),
        sidecar={"SeriesDescription": "t2_tirm_tra_dark-fluid", "AcquisitionDate": "2024-02-02"},
    )
    # Image without sidecar, non-BIDS derivative folder, empty datatype folder.
    write_nifti(root / "sub-02" / "ses-01" / "anat" / "sub-02_ses-01_T1w.nii.gz")
    write_nifti(root / "sub-02" / "ses-01" / "lesions" / "lesion_mask.nii.gz")
    (root / "sub-02" / "ses-01" / "dwi").mkdir()
    # Sidecar without image.
    (root / "sub-02" / "ses-01" / "anat" / "sub-02_ses-01_PDw.json").write_text("{}")
    # Placeholder dates in scans.tsv, 4D file.
    func = root / "sub-03" / "ses-01" / "func"
    write_nifti(func / "sub-03_ses-01_task-rest_bold.nii.gz", shape=(4, 4, 4, 5), zooms=(2, 2, 2))
    (root / "sub-03" / "ses-01" / "sub-03_ses-01_scans.tsv").write_text(
        "filename\tacq_time\nfunc/sub-03_ses-01_task-rest_bold.nii.gz\t1900-01-01T00:00:00\n"
    )
    write_nifti(root / "sub-03" / "ses-02" / "anat" / "sub-03_ses-02_T1w.nii.gz")
    return root
