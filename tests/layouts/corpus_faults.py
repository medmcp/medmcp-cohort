"""Corruption and fault-injection variants.

Expected behaviour for every one: no tool raises, each broken file or series is
reported (index problems, the row's problems column or a check_dataset
finding), and the intact data next to it is indexed as usual.
"""

from __future__ import annotations

import gzip
import os
import struct
from pathlib import Path

import nibabel as nib
import numpy as np
from pydicom import dcmread

from tests.layouts.builders import FLAIR, SAGITTAL, T1, T2, Tree, gzip_bytes, write_nifti
from tests.layouts.evaluate import Variant

GROUP = "Faults"
_GOOD = {"object_kind": "image", "is_derived": False}


def _good_nifti(t: Tree, person: str = "P001", visit: str = "visit1") -> None:
    t.nifti(
        f"{person}/{visit}/T1.nii.gz",
        person=person,
        visit=visit,
        labels={**_GOOD, "sequence": "T1"},
    )


def _good_dicom(t: Tree, folder: str = "P001/SE01", person: str = "P001") -> None:
    t.dicom_series(folder, key="intact T1", person=person, visit="v1", date="2023-03-01", preset=T1)


def _patch(path: Path, **tags: object) -> None:
    ds = dcmread(path)
    for key, value in tags.items():
        setattr(ds, key, value)
    ds.save_as(path)


def zero_byte(t: Tree) -> None:
    """Zero-byte .nii.gz, .dcm and extension-less files."""
    _good_nifti(t)
    t.raw("P001/visit1/FLAIR.nii.gz", b"")
    t.fault("P001/visit1/FLAIR.nii.gz", "zero-byte .nii.gz")
    _good_dicom(t, "P002/SE01", "P002")
    t.raw("P002/SE01/IM000099.dcm", b"")
    t.fault("P002/SE01/IM000099.dcm", "zero-byte .dcm inside a series")
    t.raw("P002/SE02/IM0001", b"")
    t.fault("P002/SE02/IM0001", "zero-byte file without extension in a series folder")


def truncated_dicom(t: Tree) -> None:
    """A DICOM file cut in its pixel data, another cut inside its header."""
    _good_dicom(t)
    t.dicom_series(
        "P001/SE02", key="FLAIR", person="P001", visit="v1", date="2023-03-01", preset=FLAIR
    )
    last = t.root / "P001" / "SE02" / "IM000006.dcm"
    last.write_bytes(last.read_bytes()[:-12])
    t.fault("P001/SE02/IM000006.dcm", "cut in the middle of PixelData")
    t.dicom_series(
        "P001/SE03",
        key="T2 header cut",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=T2,
        record=False,
        n=1,
    )
    only = t.root / "P001" / "SE03" / "IM000001.dcm"
    only.write_bytes(only.read_bytes()[:400])
    t.fault("P001/SE03", "only file of the series cut inside its header")


def truncated_nifti(t: Tree) -> None:
    """.nii.gz cut mid-stream, .nii with a full header but short data, bad gzip CRC."""
    _good_nifti(t)
    for name in ("FLAIR.nii.gz", "T2.nii", "PD.nii.gz"):
        write_nifti(t.path(f"P001/visit1/{name}"), shape=(16, 16, 16))
    cut = t.root / "P001/visit1/FLAIR.nii.gz"
    cut.write_bytes(cut.read_bytes()[: len(cut.read_bytes()) // 2])
    t.fault("P001/visit1/FLAIR.nii.gz", ".nii.gz cut mid-stream")
    short = t.root / "P001/visit1/T2.nii"
    short.write_bytes(short.read_bytes()[:400])
    t.fault("P001/visit1/T2.nii", ".nii header intact, voxel data short")
    crc = t.root / "P001/visit1/PD.nii.gz"
    raw = gzip_bytes(gzip.decompress(crc.read_bytes()))
    crc.write_bytes(raw[:-8] + struct.pack("<I", 0xDEADBEEF) + raw[-4:])
    t.fault("P001/visit1/PD.nii.gz", "gzip CRC wrong")


def no_preamble(t: Tree) -> None:
    """Raw DICOM datasets without preamble/'DICM' (with and without .dcm)."""
    _good_dicom(t)
    t.dicom_series(
        "P001/SE02",
        key="raw .dcm",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=FLAIR,
        preamble=False,
        record=False,
    )
    t.fault("P001/SE02", "raw dataset (.dcm, no preamble, no DICM)")
    t.dicom_series(
        "P001/SE03",
        key="raw no ext",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=T2,
        preamble=False,
        record=False,
        name=lambda i: f"IM{i + 1:04d}",
    )
    t.fault("P001/SE03", "raw dataset without extension (no preamble, no DICM)")


def missing_tags(t: Tree) -> None:
    """No SeriesInstanceUID; no PixelData; no ImagePosition/Orientation."""
    _good_dicom(t)
    common = {"person": "P001", "visit": "v1", "date": "2023-03-01", "record": False}
    t.dicom_series(
        "P001/no_uid",
        key="no uid",
        preset=FLAIR,
        tags={"SeriesInstanceUID": None},
        **common,  # type: ignore[arg-type]
    )
    t.fault("P001/no_uid", "no SeriesInstanceUID")
    t.dicom_series("P001/no_pixels", key="no pixels", preset=T2, pixels=False, **common)  # type: ignore[arg-type]
    t.fault("P001/no_pixels", "image SOP class without PixelData")
    t.dicom_series(
        "P001/no_geometry",
        key="no geometry",
        preset=T2.but(tags={"SeriesDescription": "t2_tse_cor"}),
        tags={"ImagePositionPatient": None, "ImageOrientationPatient": None},
        **common,  # type: ignore[arg-type]
    )
    t.fault("P001/no_geometry", "no ImagePositionPatient / ImageOrientationPatient")


def invalid_values(t: Tree) -> None:
    """Dates '20231399' and 'unknown'."""
    _good_dicom(t)
    for folder, value in (("P001/bad_date", "20231399"), ("P001/word_date", "unknown")):
        t.dicom_series(
            folder,
            key=folder,
            person="P001",
            visit="v1",
            date="2023-03-01",
            preset=FLAIR,
            study_date="",
            study_key=folder,
            tags={
                "StudyDate": value,
                "SeriesDate": value,
                "AcquisitionDate": value,
                "ContentDate": value,
            },
            record=False,
        )
        t.fault(folder, f"all dates are '{value}'")


def charsets(t: Tree) -> None:
    """UTF-8 declared but Latin-1 bytes; no charset with UTF-8 bytes; 1000-char text."""
    _good_dicom(t)
    cases = (
        ("P001/latin1_as_utf8", "ISO_IR 192", "Schäd".encode("latin-1")),
        ("P001/utf8_no_charset", None, "Schä".encode()),
    )
    for folder, charset, replacement in cases:
        t.dicom_series(
            folder,
            key=folder,
            person="P001",
            visit="v1",
            date="2023-03-01",
            preset=FLAIR.but(tags={"SeriesDescription": "t2_tirm_tra_dark-fluid XXXXX"}),
            tags={"SpecificCharacterSet": charset},
            record=False,
            n=2,
        )
        for path in (t.root / folder).iterdir():
            content = path.read_bytes()
            path.write_bytes(content.replace(b"XXXXX", replacement.ljust(5, b" ")))
        t.fault(folder, f"description bytes do not match SpecificCharacterSet {charset}")
    t.dicom_series(
        "P001/long_text",
        key="long",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=T2.but(tags={"SeriesDescription": "t2_tse_tra " + "x" * 1000}),
        record=False,
        n=2,
    )
    t.fault("P001/long_text", "SeriesDescription of 1011 characters (LO allows 64)")


def slice_faults(t: Tree) -> None:
    """Missing, duplicate and irregular slices; mixed planes or matrices; UID mix-ups."""
    _good_dicom(t)
    common = {"person": "P001", "visit": "v1", "date": "2023-03-01", "record": False}

    def write(folder: str, **extra: object) -> Path:
        t.dicom_series(folder, key=folder, preset=T2, **{**common, **extra})  # type: ignore[arg-type]
        return t.root / folder

    folder = write("P001/missing_middle")
    (folder / "IM000003.dcm").unlink()
    t.fault("P001/missing_middle", "instance 3 of 6 missing")
    folder = write("P001/duplicate_slice")
    position = dcmread(folder / "IM000003.dcm").ImagePositionPatient
    _patch(folder / "IM000004.dcm", ImagePositionPatient=position)
    t.fault("P001/duplicate_slice", "two instances at the same position")
    folder = write("P001/irregular_spacing")
    _patch(folder / "IM000006.dcm", ImagePositionPatient=[0.0, 0.0, 40.0])
    t.fault("P001/irregular_spacing", "last slice 25 mm beyond the others (3 mm spacing)")
    folder = write("P001/mixed_planes")
    for number in (4, 5, 6):
        _patch(folder / f"IM{number:06d}.dcm", ImageOrientationPatient=SAGITTAL)
    t.fault("P001/mixed_planes", "half axial, half sagittal")
    folder = write("P001/mixed_matrix")
    for number in (4, 5, 6):
        ds = dcmread(folder / f"IM{number:06d}.dcm")
        ds.Rows = ds.Columns = 8
        ds.PixelData = np.zeros((8, 8), dtype=np.uint16).tobytes()
        ds.save_as(folder / f"IM{number:06d}.dcm")
    t.fault("P001/mixed_matrix", "4x4 and 8x8 instances in one series")
    shared = t.uid("shared")
    write("P001/shared_uid/a", tags={"SeriesInstanceUID": shared})
    t.dicom_series(
        "P001/shared_uid/b",
        key="shared b",
        preset=FLAIR,
        tags={"SeriesInstanceUID": shared},
        series_number=9,
        **common,  # type: ignore[arg-type]
    )
    t.fault("P001/shared_uid", "T2 and FLAIR share one SeriesInstanceUID")
    folder = write("P001/split_uid")
    other = t.uid("split")
    for number in (4, 5, 6):
        _patch(folder / f"IM{number:06d}.dcm", SeriesInstanceUID=other)
    t.fault("P001/split_uid", "one stack split over two SeriesInstanceUIDs")


def nifti_values(t: Tree) -> None:
    """NaN/inf voxels, zero affine, qform != sform, 4D, slope 0, bad or contradicting sidecar."""
    _good_nifti(t)
    base = "P001/visit1"
    data = np.zeros((4, 4, 4), dtype=np.float32)
    data[0, 0, 0], data[1, 1, 1] = np.nan, np.inf
    write_nifti(t.path(f"{base}/nan_voxels.nii.gz"), data=data)
    t.fault(f"{base}/nan_voxels.nii.gz", "NaN and inf voxels")
    degenerate = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), None)
    degenerate.header.set_sform(np.zeros((4, 4)), code=2)
    degenerate.header.set_qform(None, code=0)
    nib.save(degenerate, str(t.path(f"{base}/zero_affine.nii.gz")))
    t.fault(f"{base}/zero_affine.nii.gz", "affine all zeros")
    image = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), np.eye(4))
    shifted = np.eye(4)
    shifted[:3, 3] = [30.0, 0.0, 0.0]
    image.set_qform(np.eye(4), code=1)
    image.set_sform(shifted, code=1)
    nib.save(image, str(t.path(f"{base}/qform_sform.nii.gz")))
    t.fault(f"{base}/qform_sform.nii.gz", "qform and sform 30 mm apart")
    write_nifti(t.path(f"{base}/T1_4d.nii.gz"), shape=(4, 4, 4, 2))
    t.fault(f"{base}/T1_4d.nii.gz", "4D where a 3D T1 is expected")
    scaled = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), np.eye(4))
    scaled.header["scl_slope"] = np.nan
    scaled.header["scl_inter"] = np.inf
    nib.save(scaled, str(t.path(f"{base}/bad_slope.nii.gz")))
    t.fault(f"{base}/bad_slope.nii.gz", "scl_slope NaN, scl_inter inf")
    write_nifti(t.path(f"{base}/FLAIR.nii.gz"))
    t.text(f"{base}/FLAIR.json", '{"SeriesDescription": "flair", "RepetitionTime": 9.0,')
    t.fault(f"{base}/FLAIR.nii.gz", "its sidecar FLAIR.json is not valid JSON")
    write_nifti(t.path(f"{base}/T2.nii.gz"))
    t.json(
        f"{base}/T2.json",
        {"SeriesDescription": "t2_tse_tra", "ReconMatrixPE": 256, "PhaseEncodingAxis": "j"},
    )
    t.fault(f"{base}/T2.nii.gz", "sidecar ReconMatrixPE 256 vs 4 voxels")


def symlinks(t: Tree) -> None:
    """A folder symlink loop, a file symlink loop and a broken symlink."""
    _good_nifti(t)
    base = t.root / "P001" / "visit1"
    os.symlink("..", base / "loop")
    t.fault("P001/visit1/loop", "folder symlink pointing to its parent")
    os.symlink("b.dcm", base / "a.dcm")
    os.symlink("a.dcm", base / "b.dcm")
    t.fault("P001/visit1/a.dcm", "file symlink loop a.dcm -> b.dcm -> a.dcm")
    os.symlink("missing.nii.gz", base / "FLAIR.nii.gz")
    t.fault("P001/visit1/FLAIR.nii.gz", "broken symlink")


def unreadable(t: Tree) -> None:
    """Files without read permission (chmod 000)."""
    _good_nifti(t)
    write_nifti(t.path("P001/visit1/FLAIR.nii.gz"))
    (t.root / "P001/visit1/FLAIR.nii.gz").chmod(0)
    t.fault("P001/visit1/FLAIR.nii.gz", "no read permission")
    _good_dicom(t, "P002/SE01", "P002")
    t.dicom_series(
        "P002/SE02",
        key="locked",
        person="P002",
        visit="v1",
        date="2023-03-01",
        preset=FLAIR,
        record=False,
        n=2,
    )
    for path in (t.root / "P002/SE02").iterdir():
        path.chmod(0)
    t.fault("P002/SE02", "DICOM files without read permission")


def hidden_files(t: Tree) -> None:
    """.DS_Store, Thumbs.db, desktop.ini, AppleDouble ._ files, __MACOSX."""
    _good_nifti(t)
    _good_dicom(t, "P002/SE01", "P002")
    junk = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        " + bytes(200)
    t.raw("P001/.DS_Store", b"\x00\x00\x00\x01Bud1" + bytes(100))
    t.raw("P001/visit1/._T1.nii.gz", junk)
    t.raw("P002/SE01/._IM000001.dcm", junk)
    t.raw("P002/Thumbs.db", bytes(512))
    t.raw("P002/desktop.ini", b"[.ShellClassInfo]\r\n")
    t.raw("__MACOSX/P002/SE01/._IM000002.dcm", junk)
    t.raw("__MACOSX/P001/visit1/._T1.nii.gz", junk)


def odd_names(t: Tree) -> None:
    """Spaces, umlauts and emoji in names; a 40-level deep path."""
    t.nifti(
        "Müller Jörg 😀/visit1/T1 Kopf ñ.nii.gz",
        person="Müller",
        visit="visit1",
        labels={**_GOOD, "sequence": "T1"},
    )
    deep = "/".join(f"level{i:02d}" for i in range(40))
    t.nifti(
        f"{deep}/P002/visit1/T1.nii.gz",
        person="P002",
        visit="visit1",
        labels={**_GOOD, "sequence": "T1"},
    )
    t.dicom_series(
        "Patient Ä 🧠/Studie 1/Serie (3) – T1",  # noqa: RUF001  # the dash is the point
        key="emoji DICOM",
        person="P003",
        visit="v1",
        date="2023-03-01",
        preset=T1,
    )


def stress(t: Tree) -> None:
    """20 000 single-frame files of 10 series in one folder."""
    for number in range(10):
        t.dicom_series(
            "dump",
            key=f"series {number}",
            person="P001",
            visit="v1",
            date="2023-03-01",
            preset=FLAIR.but(tags={"SeriesDescription": f"t2_tirm_tra_dark-fluid_{number}"}),
            series_number=number + 1,
            n=2000,
            labels={"n_slices": 2000},
            name=lambda i, k=number: f"IM{k:02d}{i:05d}",
        )


VARIANTS: list[Variant] = [
    Variant("fault_zero_byte", GROUP, "zero-byte .nii.gz / .dcm / extension-less files", zero_byte),
    Variant("fault_truncated_dicom", GROUP, "DICOM cut in pixel data / in header", truncated_dicom),
    Variant(
        "fault_truncated_nifti",
        GROUP,
        ".nii.gz cut, .nii short data, bad gzip CRC",
        truncated_nifti,
        deep_check=True,
    ),
    Variant("fault_no_preamble", GROUP, "raw DICOM without preamble/DICM", no_preamble),
    Variant(
        "fault_missing_tags", GROUP, "no SeriesInstanceUID / PixelData / geometry", missing_tags
    ),
    Variant("fault_invalid_values", GROUP, "dates '20231399' and 'unknown'", invalid_values),
    Variant(
        "fault_charsets", GROUP, "charset mismatch, UTF-8 without charset, 1000-char text", charsets
    ),
    Variant(
        "fault_slices",
        GROUP,
        "missing/duplicate/irregular slices, mixed planes/matrix, UID mix-ups",
        slice_faults,
    ),
    Variant(
        "fault_nifti_values",
        GROUP,
        "NaN voxels, zero affine, qform!=sform, 4D, bad slope, bad sidecar",
        nifti_values,
        deep_check=True,
    ),
    Variant("fault_symlinks", GROUP, "symlink loops and a broken symlink", symlinks),
    Variant("fault_unreadable", GROUP, "chmod 000 files", unreadable, non_root=True),
    Variant(
        "fault_hidden_files", GROUP, ".DS_Store, Thumbs.db, ._ AppleDouble, __MACOSX", hidden_files
    ),
    Variant("fault_odd_names", GROUP, "spaces / umlauts / emoji, 40-level deep path", odd_names),
    Variant(
        "fault_stress_20k", GROUP, "20 000 files of 10 series in one folder", stress, slow=True
    ),
]
