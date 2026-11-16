"""PACS DICOM export variants."""

from __future__ import annotations

import shutil
from collections.abc import Callable

from pydicom import dcmread
from pydicom.fileset import FileSet

from tests.layouts.builders import (
    ADC,
    AXIAL,
    BASIC_TEXT_SR,
    CORONAL,
    CT_HEAD,
    CT_STORAGE,
    DWI,
    ENCAPSULATED_PDF,
    ENHANCED_CT_STORAGE,
    ENHANCED_MR_STORAGE,
    FLAIR,
    GRAYSCALE_PR,
    JPEG2000,
    JPEG_LS,
    KEY_OBJECT,
    LOCALIZER,
    RT_STRUCT,
    SAGITTAL,
    SECONDARY_CAPTURE,
    SEG_STORAGE,
    T1,
    T1_CE,
    T2,
    XRAY_DOSE_SR,
    Preset,
    Tree,
)
from tests.layouts.evaluate import Variant

GROUP = "PACS DICOM"


def standard_visit(
    t: Tree,
    folder: Callable[[str], str],
    *,
    person: str,
    visit: str,
    date: str,
    order: int = 1,
    presets: tuple[tuple[str, Preset], ...] = (("T1", T1), ("FLAIR", FLAIR)),
    **kwargs: object,
) -> None:
    """Write one visit's series; *folder* maps a series key to its folder."""
    for number, (key, preset) in enumerate(presets, start=1):
        t.dicom_series(
            folder(key),
            key=f"{person}/{visit}/{key}",
            person=person,
            visit=visit,
            date=date,
            order=order,
            preset=preset,
            series_number=number,
            **kwargs,  # type: ignore[arg-type]
        )


def three_planes(t: Tree, folder: str) -> None:
    """Turn a 3-instance localizer into a tri-plane one (axial, coronal, sagittal)."""
    files = sorted((t.root / folder).iterdir())
    for path, iop in zip(files, (AXIAL, CORONAL, SAGITTAL), strict=False):
        ds = dcmread(path)
        ds.ImageOrientationPatient = iop
        ds.save_as(path)


def _numbered(template: str) -> Callable[[int], str]:
    """File names from a template filled with the 1-based instance number."""
    return lambda i: template.format(i + 1)


def _flat_name(t: Tree) -> Callable[[int], str]:
    return lambda _i: f"IM{t.next_number():06d}.dcm"


def flat_dump(t: Tree) -> None:
    """All files of two patients and three studies in one folder."""
    name = _flat_name(t)
    standard_visit(t, lambda _k: "", person="P001", visit="v1", date="2023-01-10", name=name)
    standard_visit(
        t,
        lambda _k: "",
        person="P001",
        visit="v2",
        date="2023-06-12",
        order=2,
        name=name,
        study_key="b",
    )
    standard_visit(t, lambda _k: "", person="P002", visit="v1", date="2023-02-01", name=name)


def no_extension(t: Tree) -> None:
    """Files without extension: IM_0001, SOP-UID names, plain words."""
    t.dicom_series(
        "P001/1",
        key="IM_",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=T1,
        name=lambda i: f"IM_{i + 1:04d}",
    )
    t.dicom_series(
        "P001/2",
        key="uidnames",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=FLAIR,
        series_number=2,
        name=lambda i: f"1.3.12.2.1107.5.2.43.66012.{2023030108000000 + i}",
    )
    t.dicom_series(
        "P001/3",
        key="words",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=T2,
        series_number=3,
        name=lambda i: f"image{'abcdef'[i]}",
    )


def dicomdir(t: Tree) -> None:
    """A media export written by pydicom's FileSet: DICOMDIR + PT000000/ST000000/..."""
    staging = "_staging"
    standard_visit(t, lambda k: f"{staging}/{k}", person="P001", visit="v1", date="2023-04-04")
    standard_visit(t, lambda k: f"{staging}/b{k}", person="P002", visit="v1", date="2023-04-05")
    fileset = FileSet()
    for path in sorted((t.root / staging).rglob("*.dcm")):
        fileset.add(path)
    fileset.write(t.root / "CD_EXPORT")
    shutil.rmtree(t.root / staging)


def mixed_patients(t: Tree) -> None:
    """Three patients' series in one export folder, same descriptions."""
    name = _flat_name(t)
    for number, person in enumerate(("P001", "P002", "P003"), start=1):
        standard_visit(
            t, lambda _k: "export", person=person, visit="v1", date=f"2023-05-0{number}", name=name
        )


def uid_folders(t: Tree) -> None:
    """Patient/Study/Series folders named by UIDs."""
    for person, date in (("P001", "2023-01-01"), ("P002", "2023-01-02")):
        patient = t.uid("dir", person)
        study = t.uid("dir", person, "study")
        standard_visit(
            t,
            lambda k, p=patient, s=study: f"{p}/{s}/{t.uid('dir', p, k)}",
            person=person,
            visit="v1",
            date=date,
            name=_numbered("{}.dcm"),
        )


def description_folders(t: Tree) -> None:
    """Folders named by patient name, study and series descriptions (spaces, umlauts)."""
    standard_visit(
        t,
        lambda k: f"MUSTERMANN^ERIKA_19600101/MRT Schädel mit KM 2023-03-01/{k} (sag) [3]",
        person="P001",
        visit="v1",
        date="2023-03-01",
        presets=(("T1 MPRAGE KM", T1_CE), ("FLAIR tra", FLAIR)),
    )
    standard_visit(
        t,
        lambda k: f"MÜLLER^HANS_19550505/MRT Schädel 2023-03-02/{k}",
        person="P002",
        visit="v1",
        date="2023-03-02",
    )


def numbered_folders(t: Tree) -> None:
    """P0001/ST0001/SE0001/IM0001 (no extension), as many PACS write them."""
    for p_number, (person, date) in enumerate((("P001", "2023-01-01"), ("P002", "2023-01-02"))):
        keys = iter(range(1, 10))
        standard_visit(
            t,
            lambda _k, n=p_number, it=keys: f"P{n + 1:04d}/ST0001/SE{next(it):04d}",
            person=person,
            visit="v1",
            date=date,
            name=_numbered("IM{:04d}"),
        )


def zip_wrapper(t: Tree) -> None:
    """ZIP-extracted wrappers: Anonymized_Export (2)/export_2024/DICOM/S00001/SER00001."""
    base = "Anonymized_Export (2)/export_2024/DICOM"
    t.text("Anonymized_Export (2)/export_2024/README.TXT", "Exported by PACS viewer\n")
    for number, (person, date) in enumerate((("P001", "2024-02-01"), ("P002", "2024-02-03"))):
        keys = iter(range(1, 10))
        standard_visit(
            t,
            lambda _k, n=number, it=keys: f"{base}/S{n + 1:05d}/SER{next(it):05d}",
            person=person,
            visit="v1",
            date=date,
            name=_numbered("IM{:05d}"),
        )


def studies_same_day(t: Tree) -> None:
    """Head and C-spine as two studies on one day: two exams (one visit day)."""
    standard_visit(
        t,
        lambda k: f"P001/head/{k}",
        person="P001",
        visit="v1",
        date="2023-05-02",
        study_key="head",
        study_description="MRT Schaedel",
    )
    t.dicom_series(
        "P001/spine/T2sag",
        key="spine T2",
        person="P001",
        visit="v2",
        date="2023-05-02",
        order=2,
        preset=T2.but(
            tags={"SeriesDescription": "t2_tse_sag_HWS", "BodyPartExamined": "CSPINE"},
            iop=SAGITTAL,
            labels={"plane": "sagittal"},
        ),
        study_key="spine",
        study_description="MRT HWS",
        study_time="100000",
    )


def studies_different_days(t: Tree) -> None:
    """Two studies one week apart: two scan visits."""
    standard_visit(t, lambda k: f"P001/a/{k}", person="P001", visit="v1", date="2023-05-02")
    standard_visit(
        t,
        lambda k: f"P001/b/{k}",
        person="P001",
        visit="v2",
        date="2023-05-09",
        order=2,
        study_key="b",
    )


def no_study_date(t: Tree) -> None:
    """No StudyDate: AcquisitionDate only, or ContentDate only."""
    t.dicom_series(
        "P001/acq",
        key="AcquisitionDate only",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=T1,
        study_date="",
        tags={"AcquisitionDate": "20230301"},
    )
    t.dicom_series(
        "P002/content",
        key="ContentDate only",
        person="P002",
        visit="v1",
        date="2023-04-15",
        preset=T1,
        study_date="",
        tags={"ContentDate": "20230415"},
    )


def series_split(t: Tree) -> None:
    """One series' instances spread over two folders."""
    t.dicom_series(
        ["P001/SE0001", "P001/SE0001_part2"],
        key="split T1",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=T1,
    )
    t.dicom_series(
        "P001/SE0002", key="FLAIR", person="P001", visit="v1", date="2023-03-01", preset=FLAIR
    )


def two_series_one_folder(t: Tree) -> None:
    """One folder holding two series."""
    for number, (key, preset) in enumerate((("T1", T1), ("FLAIR", FLAIR)), start=1):
        t.dicom_series(
            "P001/SE0001",
            key=key,
            person="P001",
            visit="v1",
            date="2023-03-01",
            preset=preset,
            series_number=number,
            name=lambda i, k=key: f"{k}_{i + 1:03d}.dcm",
        )


def non_image_objects(t: Tree) -> None:
    """Reports, presentation states, screenshots, dose, KO, RT struct, SEG."""
    visit = {"person": "P001", "visit": "v1", "date": "2023-03-01"}
    standard_visit(t, lambda k: f"P001/{k}", **visit)  # type: ignore[arg-type]
    non_image: dict[str, object] = {"object_kind": "non_image"}
    objects: list[tuple[str, str, str, str, dict[str, object], dict[str, object], bool]] = [
        ("SR report", BASIC_TEXT_SR, "SR", "Befund", non_image, {}, False),
        ("dose SR", XRAY_DOSE_SR, "SR", "Radiation Dose Information", non_image, {}, False),
        ("PR", GRAYSCALE_PR, "PR", "Presentation State", non_image, {}, False),
        ("KO", KEY_OBJECT, "KO", "Key Images", non_image, {}, False),
        ("PDF", ENCAPSULATED_PDF, "DOC", "Befundbericht", non_image, {}, False),
        ("RTSTRUCT", RT_STRUCT, "RTSTRUCT", "GTV contours", {"object_kind": "mask"}, {}, False),
        ("SEG", SEG_STORAGE, "SEG", "tumor segmentation", {"object_kind": "mask"}, {}, False),
        (
            "screenshot OT",
            SECONDARY_CAPTURE,
            "OT",
            "Screen Save",
            non_image,
            {"ImageType": ["DERIVED", "SECONDARY", "SCREEN SAVE"]},
            True,
        ),
        (
            "GE screen save MR",
            SECONDARY_CAPTURE,
            "MR",
            "Screen Save",
            non_image,
            {"ImageType": ["DERIVED", "SECONDARY", "SCREEN SAVE"]},
            True,
        ),
        (
            "Phoenix report",
            SECONDARY_CAPTURE,
            "MR",
            "PhoenixZIPReport",
            non_image,
            {"ImageType": ["ORIGINAL", "PRIMARY", "OTHER"]},
            True,
        ),
        (
            "CT dose screen",
            SECONDARY_CAPTURE,
            "CT",
            "Dose Report",
            non_image,
            {"ImageType": ["DERIVED", "SECONDARY", "OTHER"]},
            True,
        ),
        (
            "CT patient protocol",
            CT_STORAGE,
            "CT",
            "Patient Protocol",
            non_image,
            {"ImageType": ["DERIVED", "SECONDARY", "OTHER"]},
            True,
        ),
    ]
    for key, sop, modality, description, labels, tags, pixels in objects:
        t.dicom_object(
            f"P001/objects/{key.replace(' ', '_')}.dcm",
            key=key,
            sop_class=sop,
            modality=modality,
            description=description,
            labels=labels,
            tags=tags,
            pixels=pixels,
            **visit,  # type: ignore[arg-type]
        )


def enhanced_multiframe(t: Tree) -> None:
    """Enhanced MR (3D T1, multi-volume DWI) and enhanced CT, one file each."""
    visit = {"person": "P001", "visit": "v1", "date": "2023-03-01"}
    t.enhanced(
        "P001/mr_t1.dcm",
        key="enhanced 3D T1",
        sop_class=ENHANCED_MR_STORAGE,
        modality="MR",
        description="3D_T1W_TFE",
        iop=SAGITTAL,
        positions=20,
        labels={"sequence": "T1", "plane": "sagittal", "n_slices": 20, "object_kind": "image"},
        tags={"MRAcquisitionType": "3D"},
        **visit,  # type: ignore[arg-type]
    )
    t.enhanced(
        "P001/mr_dwi.dcm",
        key="enhanced DWI",
        sop_class=ENHANCED_MR_STORAGE,
        modality="MR",
        description="DWI_b1000_SENSE",
        iop=AXIAL,
        positions=10,
        repeats=3,
        labels={"sequence": "DWI", "plane": "axial", "n_slices": 10, "n_frames": 30},
        **visit,  # type: ignore[arg-type]
    )
    t.enhanced(
        "P001/ct.dcm",
        key="enhanced CT",
        sop_class=ENHANCED_CT_STORAGE,
        modality="CT",
        description="Head 1.0 Br40",
        iop=AXIAL,
        positions=12,
        labels={"sequence": "CT", "plane": "axial", "n_slices": 12, "modality": "CT"},
        tags={"ImageType": ["ORIGINAL", "PRIMARY", "AXIAL", "NONE"]},
        **visit,  # type: ignore[arg-type]
    )


def compressed(t: Tree) -> None:
    """JPEG 2000 and JPEG-LS transfer syntaxes (header real, pixels dummy)."""
    t.dicom_series(
        "P001/j2k",
        key="JPEG2000 T2",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=T2,
        transfer_syntax=JPEG2000,
    )
    t.dicom_series(
        "P001/jls",
        key="JPEG-LS FLAIR",
        person="P001",
        visit="v1",
        date="2023-03-01",
        preset=FLAIR,
        series_number=2,
        transfer_syntax=JPEG_LS,
    )


def vendor_siemens(t: Tree) -> None:
    """Siemens names, CSA private block, MOSAIC fMRI (one file per volume)."""
    visit = {"person": "P001", "visit": "v1", "date": "2023-03-01"}
    t.dicom_series("P001/t1", key="t1_mprage", preset=T1, **visit)  # type: ignore[arg-type]
    mosaic = Preset(
        tags={
            "Modality": "MR",
            "SeriesDescription": "ep2d_bold_rest_moco",
            "ProtocolName": "ep2d_bold_rest",
            "SequenceName": "*epfid2d1_64",
            "ScanningSequence": "EP",
            "MRAcquisitionType": "2D",
            "RepetitionTime": 2000.0,
            "EchoTime": 30.0,
            "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "MOSAIC"],
        },
        labels={
            "sequence": "bold",
            "is_localizer": False,
            "object_kind": "image",
            "n_slices": 36,
        },
        n=5,
        spacing=0.0,  # every volume file has the same position
    )
    t.dicom_series(
        "P001/bold",
        key="MOSAIC bold",
        preset=mosaic,
        series_number=2,
        **visit,  # type: ignore[arg-type]
    )
    # NumberOfImagesInMosaic lives in the Siemens private group 0019.
    for path in sorted((t.root / "P001" / "bold").iterdir()):
        ds = dcmread(path)
        block = ds.private_block(0x0019, "SIEMENS MR HEADER", create=True)
        block.add_new(0x0A, "US", 36)
        ds.save_as(path)


def vendor_ge(t: Tree) -> None:
    """GE names: Ax T2 FLAIR, Sag T1 3D BRAVO, ASSET calibration, 3-Pl Loc."""
    ge = {"Manufacturer": "GE MEDICAL SYSTEMS", "ManufacturerModelName": "DISCOVERY MR750"}
    visit = {"person": "P001", "visit": "v1", "date": "2023-03-01"}
    series: list[tuple[str, Preset]] = [
        (
            "Ax T2 FLAIR",
            FLAIR.but(tags={**ge, "SeriesDescription": "Ax T2 FLAIR", "SequenceName": None}),
        ),
        (
            "Sag T1 3D BRAVO",
            T1.but(
                tags={
                    **ge,
                    "SeriesDescription": "Sag T1 3D BRAVO",
                    "ProtocolName": "BRAIN ROUTINE",
                    "SequenceName": None,
                    "ScanningSequence": "GR",
                    "InversionTime": 450.0,
                    "RepetitionTime": 8.2,
                    "EchoTime": 3.2,
                }
            ),
        ),
        (
            "ASSET calibration",
            LOCALIZER.but(
                tags={**ge, "SeriesDescription": "ASSET calibration"},
                labels={"sequence": "calibration"},
                iop=AXIAL,
            ),
        ),
        (
            "3-Pl Loc",
            LOCALIZER.but(tags={**ge, "SeriesDescription": "3-Pl Loc"}, labels={"plane": "mixed"}),
        ),
    ]
    for number, (key, preset) in enumerate(series, start=1):
        t.dicom_series(
            f"P001/{number}",
            key=key,
            preset=preset,
            series_number=number,
            **visit,  # type: ignore[arg-type]
        )
    three_planes(t, "P001/4")


def vendor_philips(t: Tree) -> None:
    """Philips names and ImageType: sT1W_3D_TFE, T2W_TSE, Survey, SENSE ref."""
    ph = {"Manufacturer": "Philips Healthcare", "ManufacturerModelName": "Ingenia"}
    visit = {"person": "P001", "visit": "v1", "date": "2023-03-01"}
    series: list[tuple[str, Preset]] = [
        (
            "sT1W_3D_TFE",
            T1.but(
                tags={
                    **ph,
                    "SeriesDescription": "sT1W_3D_TFE",
                    "ProtocolName": "sT1W_3D_TFE",
                    "ImageType": ["ORIGINAL", "PRIMARY", "M_FFE", "M", "FFE"],
                    "SequenceName": None,
                    "ScanningSequence": "GR",
                    "RepetitionTime": 8.1,
                    "EchoTime": 3.7,
                    "InversionTime": None,
                }
            ),
        ),
        (
            "T2W_TSE",
            T2.but(
                tags={
                    **ph,
                    "SeriesDescription": "T2W_TSE",
                    "ImageType": ["ORIGINAL", "PRIMARY", "M_SE", "M", "SE"],
                }
            ),
        ),
        ("Survey", LOCALIZER.but(tags={**ph, "SeriesDescription": "Survey"})),
        (
            "SENSE ref",
            LOCALIZER.but(
                tags={**ph, "SeriesDescription": "SENSE-Ref_Head"},
                labels={"sequence": "calibration"},
                iop=AXIAL,
            ),
        ),
    ]
    for number, (key, preset) in enumerate(series, start=1):
        t.dicom_series(
            f"P001/{number}",
            key=key,
            preset=preset,
            series_number=number,
            **visit,  # type: ignore[arg-type]
        )


def localizers_and_reformats(t: Tree) -> None:
    """Localizers, scouts, topogram, MPR/MIP reformats, ADC and FA maps."""
    visit = {"person": "P001", "visit": "v1", "date": "2023-03-01"}
    derived_mpr = ["DERIVED", "SECONDARY", "MPR", "CSA MPR", "CSAPARALLEL", "M", "ND", "NORM"]
    series: list[tuple[str, Preset]] = [
        ("localizer 3-plane", LOCALIZER.but(labels={"plane": "mixed"})),
        (
            "AAHead_Scout",
            T1.but(
                tags={
                    "SeriesDescription": "AAHead_Scout_64ch-head-coil",
                    "ProtocolName": "AAHead_Scout_64ch-head-coil",
                    "InversionTime": None,
                    "RepetitionTime": 3.15,
                    "EchoTime": 1.37,
                },
                labels={"is_localizer": True, "sequence": "localizer"},
            ),
        ),
        (
            "AAHead_Scout MPR",
            T1.but(
                tags={
                    "SeriesDescription": "AAHead_Scout_64ch-head-coil_MPR_cor",
                    "ImageType": derived_mpr,
                },
                iop=CORONAL,
                labels={
                    "is_localizer": True,
                    "is_derived": True,
                    "sequence": "localizer",
                    "plane": "coronal",
                },
            ),
        ),
        (
            "T1 MPR cor",
            T1.but(
                tags={
                    "SeriesDescription": "t1_mprage_sag_p2_iso_MPR_cor",
                    "ImageType": derived_mpr,
                },
                iop=CORONAL,
                labels={"is_derived": True, "plane": "coronal"},
            ),
        ),
        ("DWI", DWI),
        ("ADC", ADC),
        (
            "FA",
            DWI.but(
                tags={
                    "SeriesDescription": "ep2d_diff_mddw_20_FA",
                    "ImageType": ["DERIVED", "PRIMARY", "DIFFUSION", "FA", "ND", "NORM"],
                },
                labels={"is_derived": True},
            ),
        ),
        (
            "TOF MIP",
            T1.but(
                tags={
                    "SeriesDescription": "tof_fl3d_tra_MIP_SAG",
                    "ImageType": ["DERIVED", "PRIMARY", "MIP", "ND"],
                    "InversionTime": None,
                },
                labels={"is_derived": True, "sequence": "angio"},
            ),
        ),
        (
            "Topogram",
            CT_HEAD.but(
                tags={
                    "SeriesDescription": "Topogram  0.6  T20f",
                    "ImageType": ["ORIGINAL", "PRIMARY", "LOCALIZER", "CT_SOM5 TOP"],
                },
                n=1,
                labels={"is_localizer": True, "sequence": "localizer"},
            ),
        ),
    ]
    for number, (key, preset) in enumerate(series, start=1):
        t.dicom_series(
            f"P001/{number:02d}",
            key=key,
            preset=preset,
            series_number=number,
            **visit,  # type: ignore[arg-type]
        )
    three_planes(t, "P001/01")


def anonymised_blank_id(t: Tree) -> None:
    """PatientID blank, PatientName differs."""
    for person, date in (("ANON001", "2023-03-01"), ("ANON002", "2023-03-02")):
        standard_visit(
            t,
            lambda k, p=person: f"{p}/{k}",
            person=person,
            visit="v1",
            date=date,
            patient_id="",
            patient_name=person,
        )


def anonymised_same_id(t: Tree) -> None:
    """PatientID identical ('ANONYMOUS') across two people; names and folders differ."""
    for person, date in (("A", "2023-03-01"), ("B", "2023-04-11")):
        standard_visit(
            t,
            lambda k, p=person: f"Patient_{p}/{k}",
            person=person,
            visit="v1",
            date=date,
            patient_id="ANONYMOUS",
            patient_name=f"ANON^{person}",
            study_key=person,
        )


def anonymised_same_name(t: Tree) -> None:
    """PatientName identical ('ANONYMIZED'), PatientID differs."""
    for person, date in (("P001", "2023-03-01"), ("P002", "2023-03-01")):
        standard_visit(
            t,
            lambda k, p=person: f"{p}/{k}",
            person=person,
            visit="v1",
            date=date,
            patient_name="ANONYMIZED",
        )


VARIANTS: list[Variant] = [
    Variant(
        "dicom_flat_dump",
        GROUP,
        "all files of 2 patients / 3 studies in one folder",
        flat_dump,
        order=True,
    ),
    Variant(
        "dicom_no_extension",
        GROUP,
        "files without extension (IM_0001, UID names, words)",
        no_extension,
    ),
    Variant(
        "dicom_dicomdir", GROUP, "DICOMDIR media export (PT000000/ST000000/SE000000)", dicomdir
    ),
    Variant("dicom_mixed_patients", GROUP, "3 patients mixed in one folder", mixed_patients),
    Variant("dicom_uid_folders", GROUP, "Patient/Study/Series folders named by UIDs", uid_folders),
    Variant(
        "dicom_description_folders",
        GROUP,
        "folders named by patient name / descriptions (spaces, umlauts)",
        description_folders,
        findings_absent=frozenset({"subject_id_vs_header"}),
    ),
    Variant("dicom_numbered_folders", GROUP, "P0001/ST0001/SE0001/IM0001", numbered_folders),
    Variant("dicom_zip_wrapper", GROUP, "ZIP wrapper folders export_2024/DICOM/...", zip_wrapper),
    Variant(
        "dicom_studies_same_day",
        GROUP,
        "head + spine as two studies on one day (two exams)",
        studies_same_day,
        findings_present=frozenset({"same_date_studies_kept_apart"}),
    ),
    Variant(
        "dicom_studies_different_days",
        GROUP,
        "two studies a week apart (two visits)",
        studies_different_days,
        order=True,
    ),
    Variant(
        "dicom_no_study_date",
        GROUP,
        "no StudyDate; AcquisitionDate or ContentDate only",
        no_study_date,
    ),
    Variant(
        "dicom_series_split_folders", GROUP, "one series spread over two folders", series_split
    ),
    Variant(
        "dicom_two_series_one_folder", GROUP, "two series in one folder", two_series_one_folder
    ),
    Variant(
        "dicom_non_image_objects",
        GROUP,
        "SR, dose SR, PR, KO, PDF, RTSTRUCT, SEG, screenshots, dose screens",
        non_image_objects,
        select=(({}, 2),),
    ),
    Variant(
        "dicom_enhanced_multiframe",
        GROUP,
        "enhanced MR (3D, multi-volume) and CT",
        enhanced_multiframe,
    ),
    Variant("dicom_compressed", GROUP, "JPEG 2000 / JPEG-LS transfer syntax", compressed),
    Variant("dicom_vendor_siemens", GROUP, "Siemens names, MOSAIC fMRI", vendor_siemens),
    Variant("dicom_vendor_ge", GROUP, "GE names, ASSET calibration, 3-Pl Loc", vendor_ge),
    Variant("dicom_vendor_philips", GROUP, "Philips names, Survey, SENSE ref", vendor_philips),
    Variant(
        "dicom_localizers_reformats",
        GROUP,
        "localizer, AutoAlign scout, topogram, MPR, MIP, ADC, FA",
        localizers_and_reformats,
        select=(({"modality": ["MR"], "exclude_derived": True}, 1),),
    ),
    Variant(
        "dicom_anon_blank_id", GROUP, "PatientID blank, PatientName differs", anonymised_blank_id
    ),
    Variant(
        "dicom_anon_same_id",
        GROUP,
        "PatientID identical across people, PatientName differs",
        anonymised_same_id,
    ),
    Variant(
        "dicom_anon_same_name",
        GROUP,
        "PatientName identical, PatientID differs",
        anonymised_same_name,
    ),
]
