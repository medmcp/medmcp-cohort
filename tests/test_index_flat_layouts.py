"""Flat and challenge layouts: MetaImage/NRRD, ids in file names, MSD, WMH, archives."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from medmcp_cohort.engine.dataset_index import build_series_index
from medmcp_cohort.engine.volume_header import read_volume_header
from medmcp_cohort.tools.dataset import check_dataset, index_dataset
from tests.dataset_fixtures import where, write_nifti


def write_mha(path: Path, spacing: tuple[float, float, float] = (3.3, 0.6, 0.5)) -> None:
    """A tiny MetaImage with its pixels after the header (ElementDataFile = LOCAL)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
        "TransformMatrix = 1 0 0 0 1 0 0 0 1\nOffset = -10 -20 -30\n"
        f"ElementSpacing = {spacing[0]} {spacing[1]} {spacing[2]}\nDimSize = 4 6 8\n"
        "ElementType = MET_SHORT\nElementDataFile = LOCAL\n"
    )
    path.write_bytes(header.encode() + np.zeros(4 * 6 * 8, dtype=np.int16).tobytes())


def write_nrrd(path: Path) -> None:
    """A tiny NRRD (attached raw data) with LPS space directions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "NRRD0004\ntype: short\ndimension: 3\nspace: left-posterior-superior\n"
        "sizes: 8 8 4\nspace directions: (0.5,0,0) (0,0.5,0) (0,0,4)\nkind: domain domain domain\n"
        "endian: little\nencoding: raw\nspace origin: (0,0,0)\n\n"
    )
    path.write_bytes(header.encode() + np.zeros(8 * 8 * 4, dtype=np.int16).tobytes())


# --------------------------------------------------------------------------- #
# MetaImage / NRRD
# --------------------------------------------------------------------------- #


def test_metaimage_and_nrrd_headers_are_read_without_pixels(tmp_path: Path) -> None:
    """Size, spacing and an RAS affine come from the text header."""
    write_mha(tmp_path / "a.mha")
    write_nrrd(tmp_path / "b.nrrd")
    mha = read_volume_header(tmp_path / "a.mha")
    assert (mha.shape, mha.zooms, mha.kind) == ((4, 6, 8), (3.3, 0.6, 0.5), "metaimage")
    assert np.allclose(mha.affine[:3, 3], [10, 20, -30])  # LPS offset -> RAS
    nrrd = read_volume_header(tmp_path / "b.nrrd")
    assert (nrrd.shape, nrrd.zooms, nrrd.kind) == ((8, 8, 4), (0.5, 0.5, 4.0), "nrrd")


def test_spider_layout_subjects_sequences_and_linked_masks(tmp_path: Path) -> None:
    """SPIDER: images/1_t1.mha ... -> subject 1, T1/T2; masks/ of the same name are masks."""
    root = tmp_path / "spider"
    for case in ("1", "2"):
        for name in ("t1", "t2", "t2_SPACE"):
            write_mha(root / "images" / f"{case}_{name}.mha")
            write_mha(root / "masks" / f"{case}_{name}.mha")
    write_nrrd(root / "images" / "3_t1.nrrd")
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == ["1", "2", "3"]
    assert set(frame["input_kind"]) == {"metaimage", "nrrd"}
    images = where(frame, "object_kind", "image")
    assert images["sequence"].value_counts().to_dict() == {"T2": 4, "T1": 3}
    assert set(images["plane"]) == {"sagittal", "axial"}
    masks = where(frame, "object_kind", "mask")
    assert len(masks) == 6
    assert set(masks["sequence"]) == {"segmentation"}
    assert masks["sequence_evidence"].str.contains("segmentation of images/").all()


# --------------------------------------------------------------------------- #
# Subject ids in file names
# --------------------------------------------------------------------------- #


def test_ixi_flat_sequence_folders_take_the_subject_from_the_file_name(tmp_path: Path) -> None:
    """IXI: T1/IXI002-Guys-0828-T1.nii.gz and T2/... -> one subject per id, not per folder."""
    root = tmp_path / "ixi"
    for case in ("IXI002-Guys-0828", "IXI012-HH-1211", "IXI013-HH-1212"):
        write_nifti(root / "T1" / f"{case}-T1.nii.gz")
    for case in ("IXI002-Guys-0828", "IXI012-HH-1211"):
        write_nifti(root / "T2" / f"{case}-T2.nii.gz")
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == ["IXI002", "IXI012", "IXI013"]
    assert set(frame["collection"]) == {""}
    assert where(frame, "subject_id", "IXI002")["sequence"].tolist() == ["T1", "T2"]


def test_one_patient_folder_is_not_split_by_file_names(tmp_path: Path) -> None:
    """A subject folder of named series (P01/T1.nii.gz, P01/FLAIR.nii.gz) stays one subject."""
    root = tmp_path / "data"
    for name in ("T1", "CT1", "T2", "FLAIR"):
        write_nifti(root / "Patient-001" / "week-000" / f"{name}.nii.gz")
    frame = build_series_index(root).frame
    assert set(frame["subject_id"]) == {"Patient-001"}


# --------------------------------------------------------------------------- #
# Medical Segmentation Decathlon / nnU-Net
# --------------------------------------------------------------------------- #


def test_msd_layout(tmp_path: Path) -> None:
    """imagesTr/labelsTr/imagesTs: case ids, linked labels, a held-out collection, MR modality."""
    task = tmp_path / "Task02_Heart"
    for case in ("la_003", "la_004"):
        write_nifti(task / "imagesTr" / f"{case}.nii.gz")
        write_nifti(task / "labelsTr" / f"{case}.nii.gz")
    write_nifti(task / "imagesTs" / "la_001.nii.gz")
    write_nifti(task / "imagesTs" / "la_002.nii.gz")
    (task / "dataset.json").write_text(json.dumps({"modality": {"0": "MRI"}}))
    frame = build_series_index(task).frame
    assert frame["subject_id"].nunique() == 4
    assert set(frame["collection"]) == {".", "test"}
    labels = where(frame, "object_kind", "mask")
    assert sorted(labels["subject_id"]) == ["la_003", "la_004"]
    assert labels["sequence_evidence"].str.contains("imagesTr/la_00").all()
    images = where(frame, "object_kind", "image")
    assert set(images["modality"]) == {"MR"}
    assert where(frame, "collection", "test")["subject_id"].tolist() == [
        "test/la_001",
        "test/la_002",
    ]


def test_nnunet_channels_take_their_sequence_from_dataset_json(tmp_path: Path) -> None:
    """case_0001_0000 / _0001 with channel_names {0: T2, 1: ADC}: one subject, two sequences."""
    task = tmp_path / "Dataset005_Prostate"
    for case in ("case_0001", "case_0002"):
        write_nifti(task / "imagesTr" / f"{case}_0000.nii.gz")
        write_nifti(task / "imagesTr" / f"{case}_0001.nii.gz")
        write_nifti(task / "labelsTr" / f"{case}.nii.gz")
    (task / "dataset.json").write_text(json.dumps({"channel_names": {"0": "T2", "1": "ADC"}}))
    frame = build_series_index(task).frame
    case = where(frame, "subject_id", "case_0001")
    assert sorted(case["sequence"]) == ["ADC", "T2", "segmentation"]


def test_msd_four_channel_file_names_its_channels(tmp_path: Path) -> None:
    """A 4D MSD image holding FLAIR, T1w, t1gd, T2w is not given one sequence."""
    task = tmp_path / "Task01_BrainTumour"
    write_nifti(task / "imagesTr" / "BRATS_001.nii.gz", shape=(4, 4, 4, 4))
    write_nifti(task / "labelsTr" / "BRATS_001.nii.gz")
    (task / "dataset.json").write_text(
        json.dumps({"modality": {"0": "FLAIR", "1": "T1w", "2": "t1gd", "3": "T2w"}})
    )
    frame = build_series_index(task).frame
    image = where(frame, "object_kind", "image").iloc[0]
    assert (image["subject_id"], image["sequence"], image["modality"]) == (
        "BRATS_001",
        "unknown",
        "MR",
    )
    assert "FLAIR, T1w, t1gd, T2w" in image["sequence_evidence"]


# --------------------------------------------------------------------------- #
# WMH 2017
# --------------------------------------------------------------------------- #


def test_wmh_versions_masks_and_observer_annotations(tmp_path: Path) -> None:
    """<case>/orig and /pre are one case; wmh.nii.gz and observer results are its masks."""
    root = tmp_path / "wmh"
    for split, site, case in (("training", "Utrecht", "0"), ("test", "Utrecht", "1")):
        folder = root / split / site / case
        for version in ("orig", "pre"):
            for name in ("FLAIR", "3DT1", "T1"):
                write_nifti(folder / version / f"{name}.nii.gz")
            write_nifti(folder / version / "3DT1_mask.nii.gz")
        write_nifti(folder / "wmh.nii.gz")
    write_nifti(
        root
        / "additional_annotations"
        / "observer_o3"
        / "training"
        / "Utrecht"
        / "0"
        / "result.nii.gz"
    )
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == ["test/Utrecht/1", "training/Utrecht/0"]
    case = where(frame, "subject_id", "training/Utrecht/0")
    images = where(case, "object_kind", "image")
    assert sorted(images["sequence"]) == ["FLAIR", "FLAIR", "T1", "T1", "T1", "T1"]
    derived = {
        Path(str(path)).parent.name: bool(flag)
        for path, flag in zip(images["path"], images["is_derived"], strict=True)
    }
    assert derived == {"pre": True, "orig": False}
    masks = where(case, "object_kind", "mask")
    assert sorted(Path(p).name for p in masks["path"]) == [
        "3DT1_mask.nii.gz",
        "3DT1_mask.nii.gz",
        "result.nii.gz",
        "wmh.nii.gz",
    ]


def test_pre_and_post_folders_without_orig_are_not_versions(tmp_path: Path) -> None:
    """'pre' alone (a pre-operative visit) is not taken for a preprocessed version."""
    root = tmp_path / "data"
    write_nifti(root / "P01" / "pre" / "T1.nii.gz")
    write_nifti(root / "P01" / "post" / "T1.nii.gz")
    frame = build_series_index(root).frame
    assert [bool(flag) for flag in frame["is_derived"]] == [False, False]


# --------------------------------------------------------------------------- #
# Folders without images
# --------------------------------------------------------------------------- #


def test_archives_only_are_reported_not_silent(tmp_path: Path) -> None:
    """A folder of archives says to extract them; check_dataset reports each archive."""
    root = tmp_path / "download"
    root.mkdir()
    with zipfile.ZipFile(root / "data.zip", "w") as archive:
        archive.writestr("readme.txt", "x")
    (root / "more.tar.gz").write_bytes(b"\x1f\x8b")
    result = index_dataset(root, output_dir=tmp_path / "out")
    assert result["n_series"] == 0 and result["n_archives"] == 2
    assert "extract them first" in result["no_images_note"]
    assert "extract them first" in result["_render"]
    check = check_dataset(Path(result["index_path"]), output_dir=tmp_path / "out")
    assert [(k["kind"], k["n"]) for k in check["by_kind"]] == [("archive_not_indexed", 2)]


def test_tables_only_folder_says_so(tmp_path: Path) -> None:
    """A folder of clinical tables only: 'only tables, no images', and a finding."""
    root = tmp_path / "clinical"
    root.mkdir()
    pd.DataFrame({"patient": ["P1"], "edss": [2.0]}).to_csv(root / "clinical.csv", index=False)
    result = index_dataset(root, output_dir=tmp_path / "out")
    assert "only tables" in result["no_images_note"]
    check = check_dataset(Path(result["index_path"]), output_dir=tmp_path / "out")
    assert [(k["kind"], k["n"]) for k in check["by_kind"]] == [("no_images", 1)]


# --------------------------------------------------------------------------- #
# Processed copies and relative-day visits
# --------------------------------------------------------------------------- #


def test_processed_copies_and_registration_names(tmp_path: Path) -> None:
    """FSL T1_brain is derived; FLAIR_to_T1_warped is a FLAIR, not the target T1."""
    root = tmp_path / "data"
    for name in ("T1", "T1_brain", "FLAIR_to_T1_warped"):
        write_nifti(root / "P001" / "visit1" / f"{name}.nii.gz")
    frame = build_series_index(root).frame
    facts = {
        Path(str(p)).name: (str(s), bool(d))
        for p, s, d in zip(frame["path"], frame["sequence"], frame["is_derived"], strict=True)
    }
    assert facts == {
        "T1.nii.gz": ("T1", False),
        "T1_brain.nii.gz": ("T1", True),
        "FLAIR_to_T1_warped.nii.gz": ("FLAIR", True),
    }


def test_relative_day_folders_are_ordered_sessions(tmp_path: Path) -> None:
    """day0 / day7 / day30 are sessions, ordered and 0, 7, 30 days apart (from labels)."""
    root = tmp_path / "data"
    for label in ("day30", "day0", "day7"):
        write_nifti(root / "P001" / label / "T1.nii.gz")
    frame = build_series_index(root).frame
    assert frame["session_id"].tolist() == ["day0", "day7", "day30"]
    assert frame["days_since_first_session"].tolist() == [0, 7, 30]
    assert set(frame["days_basis"]) == {"label_days"}


def test_shifts_style_sequence_mask_and_annotator_folders(tmp_path: Path) -> None:
    """Shifts MS: t1/, fg_mask/ and individual_annotators/annotator1/ hold one case each."""
    root = tmp_path / "shifts" / "dev_in"
    for case in ("6", "7"):
        write_nifti(root / "t1" / f"{case}_T1_isovox.nii.gz")
        write_nifti(root / "flair" / f"{case}_FLAIR_isovox.nii.gz")
        write_nifti(root / "fg_mask" / f"{case}_isovox_fg_mask.nii.gz")
        write_nifti(root / "individual_annotators" / "annotator1" / f"{case}_ann1_isovox.nii.gz")
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == ["6", "7"]
    case = where(frame, "subject_id", "6")
    assert sorted(case["sequence"]) == ["FLAIR", "T1", "segmentation", "segmentation"]


def test_archives_beside_images_are_only_a_note(tmp_path: Path) -> None:
    """A raw download kept next to the extracted images is an info finding, not a warning."""
    root = tmp_path / "data"
    write_nifti(root / "P01" / "T1.nii.gz")
    (root / "download.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    result = index_dataset(root, output_dir=tmp_path / "out")
    assert result["n_series"] == 1 and result["n_archives"] == 1
    check = check_dataset(Path(result["index_path"]), output_dir=tmp_path / "out")
    findings = pd.read_csv(check["discrepancies_path"])
    archive = findings[findings["kind"] == "archive_not_indexed"]
    assert archive["severity"].tolist() == ["info"]
