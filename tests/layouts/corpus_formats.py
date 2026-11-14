"""Unusual file names and formats.

DICOM named ``.img`` or gzip-compressed, media directories under other names,
instances without SeriesInstanceUID, and image formats beyond NIfTI (MGH,
Analyze, CIFTI, AFNI, MRtrix, NumPy).

Found in the second dataset batch (dcm_qa-extra, pydicom test files,
format-zoo); each variant is the smallest layout that shows one of them.
"""

from __future__ import annotations

import gzip
from typing import Any, cast

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import UID, ExplicitVRBigEndian, ExplicitVRLittleEndian

from tests.layouts.builders import FLAIR, SECONDARY_CAPTURE, T1, T2, Tree
from tests.layouts.evaluate import Variant

DICOM = "PACS DICOM"
NESTED = "Nested NIfTI"
_VISIT: dict[str, Any] = {"person": "P001", "visit": "v1", "date": "2023-03-01"}


def img_suffix(t: Tree) -> None:
    """AGFA PACS export ``011-0001.img`` (DICOM with preamble) next to an Analyze pair."""
    t.dicom_series(
        "Agfa", key="agfa T1", preset=T1, name=lambda i: f"011-{i + 1:04d}.img", **_VISIT
    )
    analyze = nib.AnalyzeImage(np.zeros((4, 4, 4), dtype=np.int16), np.diag([1.0, 1.0, 3.0, 1]))
    nib.save(analyze, str(t.path("P002/brain.img")))
    t.record_file("P002/brain.hdr", person="P002", visit="1", labels={"plane": "axial"})


def gzip_dicom(t: Tree) -> None:
    """Every instance gzip-compressed (``IM000001.dcm.gz``), as dcm_qa's Philips exports."""
    t.dicom_series("P001/SE01", key="gz T2", preset=T2, **_VISIT)
    for path in sorted((t.root / "P001" / "SE01").iterdir()):
        path.with_name(path.name + ".gz").write_bytes(gzip.compress(path.read_bytes(), mtime=0))
        path.unlink()


def _media_directory(big_endian: bool) -> Dataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID("1.2.840.10008.1.3.10")
    meta.MediaStorageSOPInstanceUID = UID("1.2.3.4.5.6.7")
    meta.TransferSyntaxUID = ExplicitVRBigEndian if big_endian else ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.FileSetID = "CD"
    ds.DirectoryRecordSequence = Sequence([])
    ds.preamble = b"\0" * 128
    return ds


def media_directories(t: Tree) -> None:
    """Philips ``DIRFILE`` and ``DICOMDIR-bigEnd``: media directories under other names."""
    t.dicom_series("P001/S1000", key="flair", preset=FLAIR, **_VISIT)
    for rel, big in (("P001/DIRFILE", False), ("P001/S1000/DIRFILE", False)):
        _media_directory(big).save_as(t.path(rel), enforce_file_format=True)
    _media_directory(True).save_as(t.path("DICOMDIR-bigEnd"), enforce_file_format=True)


def no_uid_mixed(t: Tree) -> None:
    """A T2 stack and an unrelated screenshot, both without SeriesInstanceUID, in one folder."""
    t.dicom_series("P001/SE01", key="intact T1", preset=T1, **_VISIT)
    common: dict[str, Any] = {**_VISIT, "record": False, "tags": {"SeriesInstanceUID": None}}
    t.dicom_series("P001/export", key="T2 no uid", preset=T2, **common)
    t.dicom_series(
        "P001/export",
        key="screen no uid",
        preset=T2.but(
            sop_class=SECONDARY_CAPTURE, tags={"SeriesDescription": "Screen Save", "Modality": "OT"}
        ),
        n=1,
        series_number=99,
        name=lambda i: f"SC{i + 1:06d}.dcm",
        **common,
    )
    t.fault("P001/export", "two unrelated series without SeriesInstanceUID in one folder")


def other_formats(t: Tree) -> None:
    """MGH (.mgz), CIFTI-2, AFNI, MRtrix and NumPy files next to a NIfTI."""
    labels = {"object_kind": "image", "is_derived": False}
    t.nifti(
        "P001/visit1/T1.nii.gz", person="P001", visit="visit1", labels={**labels, "sequence": "T1"}
    )
    mgh = nib.MGHImage(
        cast("Any", np.zeros((4, 4, 4), dtype=np.float32)), np.diag([1.0, 1.0, 3.0, 1])
    )
    nib.save(mgh, str(t.path("P001/visit1/FLAIR.mgz")))
    t.record_file(
        "P001/visit1/FLAIR.mgz",
        person="P001",
        visit="visit1",
        labels={**labels, "sequence": "FLAIR"},
    )
    # CIFTI-2 grayordinates: a non-image row, never a raw image series.
    t.nifti("P001/visit1/thickness.dscalar.nii", person="P001", visit="visit1", role="absent")
    t.text("P001/visit1/T2+orig.HEAD", "type = string-attribute\n")
    t.raw("P001/visit1/T2+orig.BRIK", bytes(64))
    t.text("P001/visit1/dwi.mif", "mrtrix image\ndim: 4,4,4\n")
    np.save(t.path("P001/visit1/features.npy"), np.zeros(3))


def mammography_masks(t: Tree) -> None:
    """CBIS-DDSM-like MG: a full mammogram and its "ROI mask images" series (8-bit)."""
    mammo = T2.but(
        sop_class="1.2.840.10008.5.1.4.1.1.1.2",
        tags={
            "Modality": "MG",
            "SeriesDescription": "full mammogram images",
            "ImageType": ["ORIGINAL", "PRIMARY"],
            "RepetitionTime": None,
            "EchoTime": None,
            "ScanningSequence": None,
        },
        labels={"object_kind": "image", "sequence": "XR", "is_derived": False},
        n=1,
    )
    t.dicom_series("P_00016/full", key="mammogram", preset=mammo, **_VISIT)
    t.dicom_series(
        "P_00016/roi",
        key="roi mask",
        preset=mammo.but(
            tags={"SeriesDescription": "ROI mask images"},
            labels={"object_kind": "mask", "sequence": "segmentation", "is_derived": True},
        ),
        series_number=2,
        **_VISIT,
    )


def bids_suffix_conflict(t: Tree) -> None:
    """A FLAIR filed as ``acq-FLAIR1_T1w`` whose SeriesDescription says FLAIR (ds004265)."""
    t.json("dataset_description.json", {"Name": "suffix", "BIDSVersion": "1.9.0"})
    for rel, description, sequence in (
        ("sub-01/anat/sub-01_T1w.nii.gz", "t1_mprage_sag", "T1"),
        ("sub-01/anat/sub-01_acq-FLAIR1_T1w.nii.gz", "cs_3D_Brain_VIEW_FLAIR_SHC", "FLAIR"),
    ):
        t.nifti(
            rel,
            person="sub-01",
            visit="1",
            labels={"sequence": sequence},
            sidecar={"SeriesDescription": description, "Modality": "MR"},
        )


VARIANTS: list[Variant] = [
    Variant(
        "dicom_img_suffix", DICOM, "AGFA export 011-0001.img next to an Analyze pair", img_suffix
    ),
    Variant("dicom_gzip", DICOM, "gzip-compressed instances (.dcm.gz)", gzip_dicom),
    Variant(
        "dicom_media_directories",
        DICOM,
        "DIRFILE and DICOMDIR-bigEnd: media directories under other names",
        media_directories,
    ),
    Variant(
        "dicom_no_uid_mixed",
        "Faults",
        "unrelated series without SeriesInstanceUID in one folder",
        no_uid_mixed,
        findings_present=frozenset({"missing_series_uid"}),
    ),
    Variant(
        "nifti_other_formats",
        NESTED,
        ".mgz, CIFTI-2, AFNI, MRtrix and .npy next to a NIfTI",
        other_formats,
        findings_present=frozenset({"unsupported_image_format"}),
    ),
    Variant(
        "dicom_mg_masks", DICOM, "MG 'ROI mask images' next to the mammogram", mammography_masks
    ),
    Variant(
        "bids_suffix_conflict",
        "BIDS",
        "FLAIR filed with the _T1w suffix, SeriesDescription says FLAIR",
        bids_suffix_conflict,
        findings_present=frozenset({"sequence_name_vs_content"}),
    ),
]
