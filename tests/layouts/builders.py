"""Writers for the layout corpus that record the ground truth as they write.

A :class:`Tree` is one synthetic dataset. Every image series written through it
is recorded as a :class:`SeriesTruth` (which person, which scan visit, which
date, which labels a correct index gives it), every deliberately broken file as
a :class:`Fault`. Files are tiny (4x4 pixels, a handful of instances) and every
UID is derived from the variant name, so a tree is identical on every run.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.sequence import Sequence as DicomSequence
from pydicom.uid import UID, ExplicitVRLittleEndian, ImplicitVRLittleEndian, generate_uid

AXIAL: list[float] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
CORONAL: list[float] = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
SAGITTAL: list[float] = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]

MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
ENHANCED_MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4.1"
CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
ENHANCED_CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2.1"
SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"
BASIC_TEXT_SR = "1.2.840.10008.5.1.4.1.1.88.11"
ENHANCED_SR = "1.2.840.10008.5.1.4.1.1.88.22"
XRAY_DOSE_SR = "1.2.840.10008.5.1.4.1.1.88.67"
GRAYSCALE_PR = "1.2.840.10008.5.1.4.1.1.11.1"
KEY_OBJECT = "1.2.840.10008.5.1.4.1.1.88.59"
RT_STRUCT = "1.2.840.10008.5.1.4.1.1.481.3"
SEG_STORAGE = "1.2.840.10008.5.1.4.1.1.66.4"
ENCAPSULATED_PDF = "1.2.840.10008.5.1.4.1.1.104.1"
JPEG2000 = "1.2.840.10008.1.2.4.90"
JPEG_LS = "1.2.840.10008.1.2.4.80"

Role = Literal["raw", "absent"]


@dataclass
class SeriesTruth:
    """What a correct index says about one series, known by construction.

    Attributes:
        key: Short name of the series within its variant (for messages).
        person: The person the series belongs to (ground truth, not a label).
        visit: The scan visit of that person the series belongs to.
        date: The session date a correct index reports ('' = none derivable).
        order: Position of the visit in the person's timeline (1 = first).
        labels: Index columns and their correct values (only those listed are
            compared).
        uid: SeriesInstanceUID for DICOM series ('' for files).
        rel: Path relative to the dataset root: the file, or for DICOM the
            folder(s) used when there is no UID to match.
        role: ``raw`` must be exactly one index row; ``absent`` must not be a
            raw image row (a duplicate copy, sourcedata ...).
    """

    key: str
    person: str
    visit: str
    date: str
    order: int
    labels: dict[str, object]
    uid: str = ""
    rel: str = ""
    role: Role = "raw"


@dataclass
class Fault:
    """A file or series broken on purpose.

    Attributes:
        rel: Path relative to the root (file or folder) that is broken.
        what: What is wrong with it, in words.
        may_row: Whether an index row for it is acceptable (it is excluded from
            the subject/session/row counts either way).
    """

    rel: str
    what: str
    may_row: bool = True


@dataclass
class Tree:
    """One synthetic dataset folder and its recorded ground truth."""

    root: Path
    seed: str
    truths: list[SeriesTruth] = field(default_factory=lambda: [])
    faults: list[Fault] = field(default_factory=lambda: [])
    counter: int = 0

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    def uid(self, *parts: object) -> str:
        """A UID that is the same on every run for the same *parts*."""
        return str(generate_uid(entropy_srcs=[self.seed, *map(str, parts)]))

    def path(self, rel: str) -> Path:
        """Absolute path of *rel*, with its parent folders created."""
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def next_number(self) -> int:
        """A running number for flat file names (``IM000001``)."""
        self.counter += 1
        return self.counter

    def record(self, truth: SeriesTruth) -> None:
        """Add a series to the ground truth."""
        self.truths.append(truth)

    def fault(self, rel: str, what: str, *, may_row: bool = True) -> None:
        """Record a deliberately broken file or series."""
        self.faults.append(Fault(rel, what, may_row))

    # ------------------------------------------------------------------ #
    # DICOM
    # ------------------------------------------------------------------ #

    def dicom_series(
        self,
        folder: str | Sequence[str],
        *,
        key: str,
        person: str,
        visit: str,
        date: str,
        order: int = 1,
        preset: Preset,
        patient_id: str | None = None,
        patient_name: str | None = None,
        study_date: str | None = None,
        study_time: str = "080000",
        study_key: str = "",
        study_description: str = "MRT Schaedel",
        series_number: int = 1,
        series_time: str | None = None,
        n: int | None = None,
        name: Callable[[int], str] | None = None,
        labels: dict[str, object] | None = None,
        role: Role = "raw",
        record: bool = True,
        tags: dict[str, object] | None = None,
        transfer_syntax: str = ExplicitVRLittleEndian,
        preamble: bool = True,
        pixels: bool = True,
    ) -> str:
        """Write a classic single-frame series and record its truth; return the UID.

        Args:
            folder: Folder relative to the root; a sequence spreads the instances
                round-robin over several folders (a series split across folders).
            key: Name of the series in messages.
            person: Ground-truth person.
            visit: Ground-truth visit of that person.
            date: Session date a correct index reports.
            order: Visit position in the person's timeline.
            preset: Sequence preset (tags + expected labels).
            patient_id: PatientID (default: *person*); '' writes an empty tag.
            patient_name: PatientName (default: ``DOE^<person>``).
            study_date: StudyDate written ('' omits the tag; default *date*
                without dashes).
            study_time: StudyTime.
            study_key: Distinguishes studies of one person and visit.
            study_description: StudyDescription.
            series_number: SeriesNumber.
            series_time: SeriesTime (default *study_time* + series_number minutes).
            n: Number of instances (default from the preset).
            name: File name of instance *i* (default ``IM000001.dcm`` style).
            labels: Expected labels overriding the preset's.
            role: ``raw`` or ``absent`` (see :class:`SeriesTruth`).
            record: False writes the files without recording a truth.
            tags: Extra or overriding DICOM tags.
            transfer_syntax: Transfer syntax UID of the files.
            preamble: False writes raw datasets without preamble and ``DICM``.
            pixels: False leaves out PixelData (and the pixel module).
        """
        folders = [folder] if isinstance(folder, str) else list(folder)
        count = n if n is not None else preset.n
        series_uid = self.uid("series", person, visit, key)
        study_uid = self.uid("study", person, visit, study_key)
        frame_uid = self.uid("frame", person, visit, study_key)
        iop = preset.iop
        normal = np.cross(np.asarray(iop[:3]), np.asarray(iop[3:]))
        written_date = date.replace("-", "") if study_date is None else study_date
        hour, minute = int(study_time[:2]), int(study_time[2:4]) + series_number
        time = series_time or f"{hour + minute // 60:02d}{minute % 60:02d}00"
        for i in range(count):
            values: dict[str, object] = {
                "SpecificCharacterSet": "ISO_IR 100",
                "PatientName": patient_name if patient_name is not None else f"DOE^{person}",
                "PatientID": person if patient_id is None else patient_id,
                "PatientBirthDate": "19600101",
                "PatientSex": "F",
                "PatientAge": "060Y",
                "StudyInstanceUID": study_uid,
                "StudyTime": study_time,
                "StudyDescription": study_description,
                "AccessionNumber": f"A{study_uid[-8:]}",
                "StudyID": "1",
                "SeriesInstanceUID": series_uid,
                "SeriesNumber": series_number,
                "SeriesTime": time,
                "AcquisitionTime": time,
                "ContentTime": time,
                "InstanceNumber": i + 1,
                "FrameOfReferenceUID": frame_uid,
                "ImagePositionPatient": [float(v) for v in normal * preset.spacing * i],
                "ImageOrientationPatient": iop,
                "PixelSpacing": [0.9, 0.9],
                "SliceThickness": preset.spacing,
                "Manufacturer": "SIEMENS",
                "ManufacturerModelName": "Skyra",
                "MagneticFieldStrength": 3,
                "BodyPartExamined": "HEAD",
                **preset.tags,
                **(tags or {}),
            }
            if written_date:
                values.setdefault("StudyDate", written_date)
                values.setdefault("SeriesDate", written_date)
                values.setdefault("AcquisitionDate", written_date)
                values.setdefault("ContentDate", written_date)
            values = {k: v for k, v in values.items() if v is not None}
            target_folder = folders[i % len(folders)]
            file_name = name(i) if name is not None else f"IM{i + 1:06d}.dcm"
            write_instance(
                self.path(f"{target_folder}/{file_name}" if target_folder else file_name),
                preset.sop_class,
                values,
                uid=self.uid("sop", series_uid, i),
                transfer_syntax=transfer_syntax,
                preamble=preamble,
                pixels=pixels,
            )
        if record:
            self.record(
                SeriesTruth(
                    key=key,
                    person=person,
                    visit=visit,
                    date=date,
                    order=order,
                    labels={**preset.labels, **(labels or {})},
                    uid=series_uid,
                    rel=folders[0],
                    role=role,
                )
            )
        return series_uid

    def dicom_object(
        self,
        rel: str,
        *,
        key: str,
        person: str,
        visit: str,
        date: str,
        sop_class: str,
        modality: str,
        description: str,
        labels: dict[str, object],
        order: int = 1,
        study_key: str = "",
        tags: dict[str, object] | None = None,
        pixels: bool = False,
    ) -> str:
        """Write one non-image (or secondary-capture) instance and record it."""
        series_uid = self.uid("series", person, visit, key)
        values: dict[str, object] = {
            "SpecificCharacterSet": "ISO_IR 100",
            "PatientName": f"DOE^{person}",
            "PatientID": person,
            "PatientSex": "F",
            "StudyInstanceUID": self.uid("study", person, visit, study_key),
            "StudyDate": date.replace("-", ""),
            "StudyTime": "080000",
            "SeriesDate": date.replace("-", ""),
            "ContentDate": date.replace("-", ""),
            "ContentTime": "093000",
            "SeriesTime": "093000",
            "StudyDescription": "MRT Schaedel",
            "SeriesInstanceUID": series_uid,
            "SeriesNumber": 900 + len(self.truths),
            "InstanceNumber": 1,
            "Modality": modality,
            "SeriesDescription": description,
            "Manufacturer": "SIEMENS",
            **(tags or {}),
        }
        write_instance(
            self.path(rel),
            sop_class,
            values,
            uid=self.uid("sop", series_uid),
            pixels=pixels,
        )
        self.record(
            SeriesTruth(
                key=key,
                person=person,
                visit=visit,
                date=date,
                order=order,
                labels=labels,
                uid=series_uid,
                rel=str(Path(rel).parent),
            )
        )
        return series_uid

    def enhanced(
        self,
        rel: str,
        *,
        key: str,
        person: str,
        visit: str,
        date: str,
        sop_class: str,
        modality: str,
        description: str,
        iop: list[float],
        positions: int,
        repeats: int = 1,
        labels: dict[str, object],
        tags: dict[str, object] | None = None,
    ) -> str:
        """Write an enhanced multi-frame file (``positions`` x ``repeats`` frames)."""
        series_uid = self.uid("series", person, visit, key)
        frames = positions * repeats
        normal = np.cross(np.asarray(iop[:3]), np.asarray(iop[3:]))
        values: dict[str, object] = {
            "PatientName": f"DOE^{person}",
            "PatientID": person,
            "StudyInstanceUID": self.uid("study", person, visit, ""),
            "StudyDate": date.replace("-", ""),
            "StudyTime": "080000",
            "SeriesInstanceUID": series_uid,
            "SeriesNumber": 5,
            "SeriesDescription": description,
            "Modality": modality,
            "NumberOfFrames": frames,
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "NONE"],
            "InstanceNumber": 1,
            "Manufacturer": "Philips",
            "ContentDate": date.replace("-", ""),
            "AcquisitionDateTime": date.replace("-", "") + "081500",
            **(tags or {}),
        }
        per_frame: list[Dataset] = []
        for _ in range(repeats):
            for k in range(positions):
                position = Dataset()
                position.ImagePositionPatient = [float(v) for v in normal * 1.5 * k]
                item = Dataset()
                item.PlanePositionSequence = DicomSequence([position])
                per_frame.append(item)
        orientation = Dataset()
        orientation.ImageOrientationPatient = iop
        measures = Dataset()
        measures.PixelSpacing = [1.0, 1.0]
        measures.SliceThickness = 1.5
        shared = Dataset()
        shared.PlaneOrientationSequence = DicomSequence([orientation])
        shared.PixelMeasuresSequence = DicomSequence([measures])
        if modality == "MR":
            timing = Dataset()
            timing.RepetitionTime = 8.1
            shared.MRTimingAndRelatedParametersSequence = DicomSequence([timing])
            echo = Dataset()
            echo.EffectiveEchoTime = 3.7
            shared.MREchoSequence = DicomSequence([echo])
        values["SharedFunctionalGroupsSequence"] = DicomSequence([shared])
        values["PerFrameFunctionalGroupsSequence"] = DicomSequence(per_frame)
        write_instance(
            self.path(rel), sop_class, values, uid=self.uid("sop", series_uid), frames=frames
        )
        self.record(
            SeriesTruth(
                key=key,
                person=person,
                visit=visit,
                date=date,
                order=1,
                labels=labels,
                uid=series_uid,
                rel=str(Path(rel).parent),
            )
        )
        return series_uid

    # ------------------------------------------------------------------ #
    # NIfTI and other files
    # ------------------------------------------------------------------ #

    def nifti(
        self,
        rel: str,
        *,
        person: str,
        visit: str,
        date: str = "",
        order: int = 1,
        labels: dict[str, object] | None = None,
        sidecar: dict[str, object] | None = None,
        shape: tuple[int, ...] = (4, 4, 4),
        zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
        affine: np.ndarray | None = None,
        role: Role = "raw",
        record: bool = True,
        key: str = "",
    ) -> Path:
        """Write a tiny NIfTI (``.nii`` or ``.nii.gz``), optional sidecar, record it."""
        target = self.path(rel)
        write_nifti(target, shape=shape, zooms=zooms, affine=affine)
        if sidecar is not None:
            stem = rel[: -len(".nii.gz")] if rel.endswith(".nii.gz") else rel[: -len(".nii")]
            self.json(f"{stem}.json", sidecar)
        if record:
            self.record(
                SeriesTruth(
                    key=key or rel,
                    person=person,
                    visit=visit,
                    date=date,
                    order=order,
                    labels=labels or {},
                    rel=rel,
                    role=role,
                )
            )
        return target

    def record_file(
        self,
        rel: str,
        *,
        person: str,
        visit: str,
        date: str = "",
        order: int = 1,
        labels: dict[str, object] | None = None,
    ) -> None:
        """Record an image file written by other means (``.mha``, ``.nrrd`` ...)."""
        self.record(
            SeriesTruth(
                key=rel,
                person=person,
                visit=visit,
                date=date,
                order=order,
                labels=labels or {},
                rel=rel,
            )
        )

    def json(self, rel: str, content: object) -> None:
        """Write a JSON file."""
        self.path(rel).write_text(json.dumps(content, indent=1), encoding="utf-8")

    def text(self, rel: str, content: str) -> None:
        """Write a text file (tables, .bidsignore, README ...)."""
        self.path(rel).write_text(content, encoding="utf-8")

    def raw(self, rel: str, content: bytes) -> Path:
        """Write bytes as they are."""
        target = self.path(rel)
        target.write_bytes(content)
        return target


@dataclass(frozen=True)
class Preset:
    """Tags of one kind of series and the labels a correct index gives it."""

    tags: dict[str, object]
    labels: dict[str, object]
    iop: list[float] = field(default_factory=lambda: list(AXIAL))
    sop_class: str = MR_STORAGE
    n: int = 6
    spacing: float = 3.0

    def but(
        self,
        *,
        tags: dict[str, object] | None = None,
        labels: dict[str, object] | None = None,
        iop: list[float] | None = None,
        sop_class: str | None = None,
        n: int | None = None,
        spacing: float | None = None,
    ) -> Preset:
        """A copy with some tags, labels or geometry changed."""
        return Preset(
            tags={**self.tags, **(tags or {})},
            labels={**self.labels, **(labels or {})},
            iop=self.iop if iop is None else iop,
            sop_class=self.sop_class if sop_class is None else sop_class,
            n=self.n if n is None else n,
            spacing=self.spacing if spacing is None else spacing,
        )


_IMAGE = {"object_kind": "image", "is_derived": False, "is_localizer": False}

T1 = Preset(
    tags={
        "Modality": "MR",
        "SeriesDescription": "t1_mprage_sag_p2_iso",
        "ProtocolName": "t1_mprage_sag_p2_iso",
        "SequenceName": "*tfl3d1_16ns",
        "ScanningSequence": "GR\\IR",
        "SequenceVariant": "SK\\SP\\MP",
        "MRAcquisitionType": "3D",
        "RepetitionTime": 2300.0,
        "EchoTime": 2.98,
        "InversionTime": 900.0,
        "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "NORM"],
    },
    labels={**_IMAGE, "sequence": "T1", "plane": "sagittal", "contrast": "unknown"},
    iop=SAGITTAL,
    n=4,
    spacing=1.0,
)
T1_CE = T1.but(
    tags={
        "SeriesDescription": "t1_mprage_sag_p2_iso KM",
        "ContrastBolusAgent": "Gadovist",
    },
    labels={"contrast": "yes"},
)
FLAIR = Preset(
    tags={
        "Modality": "MR",
        "SeriesDescription": "t2_tirm_tra_dark-fluid_4mm",
        "ProtocolName": "t2_tirm_tra_dark-fluid_4mm",
        "SequenceName": "*tir2d1_16",
        "ScanningSequence": "SE\\IR",
        "MRAcquisitionType": "2D",
        "RepetitionTime": 9000.0,
        "EchoTime": 81.0,
        "InversionTime": 2500.0,
        "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "NORM"],
    },
    labels={**_IMAGE, "sequence": "FLAIR", "plane": "axial", "contrast": "unknown"},
)
T2 = Preset(
    tags={
        "Modality": "MR",
        "SeriesDescription": "t2_tse_tra_512",
        "ProtocolName": "t2_tse_tra_512",
        "SequenceName": "*tse2d1_15",
        "ScanningSequence": "SE",
        "MRAcquisitionType": "2D",
        "RepetitionTime": 5000.0,
        "EchoTime": 98.0,
        "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "NORM"],
    },
    labels={**_IMAGE, "sequence": "T2", "plane": "axial", "contrast": "unknown"},
)
DWI = Preset(
    tags={
        "Modality": "MR",
        "SeriesDescription": "ep2d_diff_b1000_tra_TRACEW",
        "ProtocolName": "ep2d_diff_b1000_tra",
        "SequenceName": "*ep_b1000t",
        "ScanningSequence": "EP",
        "MRAcquisitionType": "2D",
        "RepetitionTime": 5600.0,
        "EchoTime": 89.0,
        "ImageType": ["ORIGINAL", "PRIMARY", "DIFFUSION", "TRACEW", "ND", "NORM"],
    },
    labels={**_IMAGE, "sequence": "DWI", "plane": "axial"},
)
ADC = DWI.but(
    tags={
        "SeriesDescription": "ep2d_diff_b1000_tra_ADC",
        "ImageType": ["DERIVED", "PRIMARY", "DIFFUSION", "ADC", "ND", "NORM"],
    },
    labels={"sequence": "ADC", "is_derived": True},
)
LOCALIZER = Preset(
    tags={
        "Modality": "MR",
        "SeriesDescription": "localizer",
        "ProtocolName": "localizer",
        "SequenceName": "*fl2d1",
        "ScanningSequence": "GR",
        "MRAcquisitionType": "2D",
        "RepetitionTime": 8.6,
        "EchoTime": 4.0,
        "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "NORM"],
    },
    labels={"object_kind": "image", "is_localizer": True, "sequence": "localizer"},
    n=3,
    spacing=7.0,
)
CT_HEAD = Preset(
    tags={
        "Modality": "CT",
        "SeriesDescription": "Kopf nativ 5.0 H30s",
        "ProtocolName": "Kopf_nativ",
        "ImageType": ["ORIGINAL", "PRIMARY", "AXIAL", "CT_SOM5 SPI"],
        "ConvolutionKernel": "H30s",
        "KVP": 120,
        "RescaleIntercept": -1024,
        "RescaleSlope": 1,
        "Manufacturer": "SIEMENS",
        "ManufacturerModelName": "SOMATOM Definition AS+",
    },
    labels={**_IMAGE, "sequence": "CT", "plane": "axial", "modality": "CT"},
    sop_class=CT_STORAGE,
    n=6,
    spacing=5.0,
)


def write_instance(
    path: Path,
    sop_class: str,
    tags: dict[str, object],
    *,
    uid: str,
    pixels: bool = True,
    frames: int = 1,
    transfer_syntax: str = ExplicitVRLittleEndian,
    preamble: bool = True,
) -> None:
    """Write one DICOM instance with 4x4 pixels (or none) and the given tags.

    A compressed *transfer_syntax* gets encapsulated dummy fragments: the
    header is real, the pixel data is not decodable, which is all a
    header-only index needs.
    """
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID(sop_class)
    meta.MediaStorageSOPInstanceUID = UID(uid)
    meta.TransferSyntaxUID = UID(transfer_syntax)
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = uid
    if pixels:
        ds.Rows = ds.Columns = 4
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
    for key, value in tags.items():
        setattr(ds, key, value)
    if pixels:
        if transfer_syntax in (ExplicitVRLittleEndian, ImplicitVRLittleEndian):
            ds.PixelData = np.zeros((frames, 4, 4), dtype=np.uint16).tobytes()
        else:
            ds.PixelData = encapsulate([b"\xff\x4f\xff\x51" + bytes(28)] * frames)
            ds["PixelData"].VR = "OB"
    if preamble:
        ds.save_as(path, enforce_file_format=True)
    else:
        # A raw dataset: no 128-byte preamble, no 'DICM', no file meta.
        del ds.file_meta
        ds.save_as(path, implicit_vr=True, little_endian=True)


def write_nifti(
    path: Path,
    *,
    shape: tuple[int, ...] = (4, 4, 4),
    zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
    affine: np.ndarray | None = None,
    data: np.ndarray | None = None,
) -> None:
    """Write a NIfTI (``.nii`` or ``.nii.gz`` by suffix) with a diagonal affine."""
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.diag([*zooms, 1.0]) if affine is None else affine
    voxels = np.zeros(shape, dtype=np.int16) if data is None else data
    nib.save(nib.Nifti1Image(voxels, matrix), str(path))


def meta_image(shape: tuple[int, int, int] = (4, 4, 4)) -> bytes:
    """A minimal MetaImage (``.mha``) with inline zero data."""
    header = (
        "ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
        "TransformMatrix = 1 0 0 0 1 0 0 0 1\nOffset = 0 0 0\nElementSpacing = 1 1 1\n"
        f"DimSize = {shape[0]} {shape[1]} {shape[2]}\nElementType = MET_SHORT\n"
        "ElementDataFile = LOCAL\n"
    )
    return header.encode() + bytes(2 * shape[0] * shape[1] * shape[2])


def nrrd_image(shape: tuple[int, int, int] = (4, 4, 4)) -> bytes:
    """A minimal NRRD with raw zero data."""
    header = (
        "NRRD0004\ntype: short\ndimension: 3\nspace: left-posterior-superior\n"
        f"sizes: {shape[0]} {shape[1]} {shape[2]}\n"
        "space directions: (1,0,0) (0,1,0) (0,0,1)\nendian: little\nencoding: raw\n"
        "space origin: (0,0,0)\n\n"
    )
    return header.encode() + bytes(2 * shape[0] * shape[1] * shape[2])


def gzip_bytes(content: bytes) -> bytes:
    """*content* gzip-compressed with a fixed mtime (deterministic)."""
    return gzip.compress(content, mtime=0)
