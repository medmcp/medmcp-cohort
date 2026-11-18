"""Index facts the held-out rehearsal found missing.

Exams vs same-day studies, b-values, MP2RAGE images, a gradient echo named T2,
coverage and BIDS entities. The trees mimic what the open collections hold
(ACRIN 6667 stored twice, CPTAC-PDA fragment and abdomen + chest studies, QIN
prostate b0/b1400 in one series, LEMON MP2RAGE, ACRIN 865 "BILAT T2 GRE", CPTAC
C3N-00957 lung bases); no downloads.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom.uid import generate_uid

from medmcp_cohort.engine.dataset_index import (
    build_series_index,
    instance_b_value,
    same_day_studies,
)
from medmcp_cohort.engine.dataset_query import query_index, select_from_index
from medmcp_cohort.engine.series_rules import AcquisitionParams, classify_sequence
from medmcp_cohort.tools.dataset import index_dataset, summarize_dataset
from medmcp_cohort.tools.dataset import query_index as query_tool
from tests.dataset_fixtures import MR_STORAGE, base_dataset, where, write_nifti, write_series

CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"


def _stack(
    folder: Path,
    *,
    patient: str,
    study_uid: str,
    study_description: str,
    description: str,
    time: str,
    n: int,
    number: int,
    z0: float = 0.0,
    step: float = 3.0,
    modality: str = "CT",
    **tags: object,
) -> None:
    """Write an axial stack of *n* images, ``step`` mm apart from ``z0`` downwards."""
    folder.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    for i in range(n):
        ds = base_dataset(
            CT_STORAGE if modality == "CT" else MR_STORAGE,
            Modality=modality,
            PatientID=patient,
            StudyDate="20020111",
            StudyInstanceUID=study_uid,
            StudyDescription=study_description,
            SeriesInstanceUID=series_uid,
            SeriesDescription=description,
            SeriesNumber=number,
            SeriesTime=time,
            InstanceNumber=i + 1,
            ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ImagePositionPatient=[0.0, 0.0, z0 - step * i],
            PixelSpacing=[1.0, 1.0],
            SliceThickness=step,
            **tags,
        )
        ds.PixelData = np.zeros((2, 2), dtype=np.uint16).tobytes()
        ds.save_as(folder / f"{i:03d}.dcm", enforce_file_format=True)


# --------------------------------------------------------------------------- #
# 1. Exams: copies, fragments and separate exams on one day
# --------------------------------------------------------------------------- #


def _abdomen_and_chest(root: Path) -> None:
    """CPTAC C3L-03743: an abdomen CT and a chest CT, two studies, one day."""
    for number, (description, time) in enumerate((("ART ST", "112855"), ("VENOUS", "113100"))):
        _stack(
            root / "abd" / description,
            patient="C3L-03743",
            study_uid="1.9.1",
            study_description="CT ABDOMEN WO+W CONTRAST",
            description=description,
            time=time,
            n=30,
            number=number + 3,
        )
    _stack(
        root / "chest" / "lung",
        patient="C3L-03743",
        study_uid="1.9.2",
        study_description="CT CHEST WO CONTRAST",
        description="CHEST LUNG",
        time="122309",
        n=30,
        number=3,
        z0=150.0,
        ConvolutionKernel="LUNG",
    )


def test_abdomen_and_chest_studies_on_one_day_are_two_exams(tmp_path: Path) -> None:
    """Two different exams on one day are two sessions; visit_id keeps the day."""
    root = tmp_path / "cptac"
    _abdomen_and_chest(root)
    frame = build_series_index(root).frame
    sessions = frame.drop_duplicates("session_id").sort_values("session_index")
    assert sessions["session_id"].tolist() == [
        "2002-01-11_CT-ABDOMEN-WO-W-CONTRAST",
        "2002-01-11_CT-CHEST-WO-CONTRAST",
    ]
    assert set(frame["visit_id"]) == {"2002-01-11"}
    assert set(frame["study_relation"]) == {"separate exam"}
    facts = same_day_studies(frame)
    assert (facts["n_days"], facts["n_separate_exams"]) == (1, 2)
    assert "2 separate exams share their day" in facts["note"]


def test_study_stored_twice_counts_once(tmp_path: Path) -> None:
    """ACRIN 300: the same exam under two StudyInstanceUIDs (one series fewer) is one exam."""
    root = tmp_path / "acrin"
    for study, numbers in (("1.7.1", (101, 201, 301)), ("1.7.2", (101, 201))):
        for number in numbers:
            _stack(
                root / study / str(number),
                patient="ACRIN-300",
                study_uid=study,
                study_description="MRM",
                description=f"series {number}",
                time=f"13{number // 100:02d}00",
                n=20,
                number=number,
                modality="MR",
            )
    frame = build_series_index(root).frame
    assert frame["session_id"].nunique() == 1
    copy = where(frame, "study_uid", "1.7.2")
    assert set(copy["study_relation"]) == {"copy"}
    assert set(copy["related_study_uid"]) == {"1.7.1"}
    assert copy["problems"].str.contains("study stored twice").all()
    assert set(where(frame, "study_uid", "1.7.1")["study_relation"]) == {""}
    facts = same_day_studies(frame)
    assert (facts["n_copies"], facts["n_separate_exams"]) == (1, 0)
    assert "stored twice" in facts["note"]


def test_one_image_study_is_a_fragment_of_the_exam(tmp_path: Path) -> None:
    """CPTAC C3L-03622: a one-image study beside the exam is not an exam of its own."""
    root = tmp_path / "frag"
    _stack(
        root / "main",
        patient="C3L-03622",
        study_uid="1.6.1",
        study_description="CT ABDOMEN + PELVIS",
        description="AXIAL ABDOMEN PELVIS",
        time="183837",
        n=40,
        number=3,
    )
    _stack(
        root / "orphan",
        patient="C3L-03622",
        study_uid="1.6.2",
        study_description="CT ABDOMEN + PELVIS",
        description="COR ABD 3",
        time="190000",
        n=1,
        number=602,
    )
    frame = build_series_index(root).frame
    assert frame["session_id"].nunique() == 1
    fragment = where(frame, "study_uid", "1.6.2")
    assert set(fragment["study_relation"]) == {"fragment"}
    assert fragment["problems"].str.contains("fragment study").all()
    assert same_day_studies(frame)["n_fragments"] == 1


def test_summaries_report_same_day_studies_in_words(tmp_path: Path) -> None:
    """index_dataset and summarize_dataset say how same-day studies were counted."""
    root = tmp_path / "cptac"
    _abdomen_and_chest(root)
    out = tmp_path / "work"
    indexed = index_dataset(root, out)
    assert indexed["n_sessions"] == 2
    assert indexed["same_day_studies"]["n_separate_exams"] == 2
    assert any(
        "two separate exams on one day" in line for line in indexed.get("tell_the_user") or []
    )
    assert "TELL THE USER" in indexed["_render"]
    summary = summarize_dataset(out)
    assert (summary["n_sessions"], summary["n_visits"]) == (2, 1)
    assert "separate exams" in str(summary["same_day_studies"]["note"])
    assert any("two separate exams" in line for line in summary.get("tell_the_user") or [])
    sessions = pd.read_csv(summary["sessions_path"], keep_default_na=False)
    assert set(sessions["visit_id"]) == {"2002-01-11"}
    assert set(sessions["study_relation"]) == {"separate exam"}


# --------------------------------------------------------------------------- #
# 2. b-values
# --------------------------------------------------------------------------- #


def _dwi(folder: Path, b_values: list[int], *, private_ge: bool = False) -> None:
    """QIN prostate: one DWI series, every position once per b-value."""
    folder.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    positions = 4
    for k, b in enumerate(b_values):
        for i in range(positions):
            ds = base_dataset(
                MR_STORAGE,
                PatientID="PCAMPMRI-00001",
                StudyDate="19940620",
                StudyInstanceUID="1.5.1",
                SeriesInstanceUID=series_uid,
                SeriesDescription="DWI",
                SeriesNumber=9,
                InstanceNumber=k * positions + i + 1,
                ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                ImagePositionPatient=[0.0, 0.0, -4.0 * i],
                PixelSpacing=[1.0, 1.0],
                SliceThickness=4.0,
                ScanningSequence=["EP", "SE"],
            )
            if private_ge:
                block = ds.private_block(0x0043, "GEMS_PARM_01", create=True)
                block.add_new(0x39, "IS", [b, 8, 0, 0])
            else:
                ds.DiffusionBValue = b
            ds.PixelData = np.zeros((2, 2), dtype=np.uint16).tobytes()
            ds.save_as(folder / f"{k}_{i:03d}.dcm", enforce_file_format=True)


def test_dwi_with_two_b_values_in_one_series(tmp_path: Path) -> None:
    """b0 and b1400 images in one series: two b-values, two images per position."""
    root = tmp_path / "qin"
    _dwi(root / "std", [0, 1400])
    _dwi(root / "ge", [0, 1400], private_ge=True)
    write_series(
        root / "adc",
        patient="PCAMPMRI-00001",
        study_date="19940620",
        study_uid="1.5.1",
        description="Apparent Diffusion Coefficient",
        n=4,
        ImageType=["DERIVED", "SECONDARY", "PROCESSED"],
    )
    frame = build_series_index(root).frame
    dwi = where(frame, "sequence", "DWI")
    assert len(dwi) == 2
    for _, row in dwi.iterrows():
        assert (row["b_values"], row["n_b_values"], row["max_b_value"]) == ("0;1400", 2, 1400)
        assert row["images_per_position"] == 2
        assert row["diffusion_role"] == "acquired"
    adc = where(frame, "sequence", "ADC").iloc[0]
    assert (adc["b_values"], adc["diffusion_role"]) == ("", "ADC")


def test_high_b_dwi_is_found_by_select_and_query(tmp_path: Path) -> None:
    """'High-b DWI' is a criterion (min_b_value) and a query field, never the ADC."""
    root = tmp_path / "qin"
    _dwi(root / "std", [0, 1400])
    out = tmp_path / "work"
    index_dataset(root, out)
    from medmcp_cohort.engine.dataset_query import load_index

    frame = load_index(out)
    picked = select_from_index(frame, {"min_b_value": 800}).selected
    assert picked["series_description"].tolist() == ["DWI"]
    assert select_from_index(frame, {"min_b_value": 2000}).selected.empty
    counted = query_index(frame, {"b_values": "0;1400"}, ["diffusion_role"])
    assert counted.n_series == 1
    assert query_tool(out, {"n_b_values": "2"})["n_series"] == 1


def test_bids_bval_file_gives_the_b_values(tmp_path: Path) -> None:
    """A BIDS DWI takes its b-values from the .bval beside it (shells within 50 s/mm²)."""
    root = tmp_path / "bids"
    image = root / "sub-01" / "dwi" / "sub-01_dwi.nii.gz"
    write_nifti(image, shape=(4, 4, 4, 5))
    image.with_name("sub-01_dwi.bval").write_text("0 995 1000 1005 2000\n")
    row = build_series_index(root).frame.iloc[0]
    assert (row["b_values"], row["n_b_values"], row["max_b_value"]) == ("0;1000;2000", 3, 2000)
    assert row["images_per_position"] == 5


def test_private_b_value_needs_its_creator() -> None:
    """A GE b-value is read only under the GEMS_PARM_01 creator, with its 10^9 offset gone."""
    ds = base_dataset(MR_STORAGE)
    block = ds.private_block(0x0043, "GEMS_PARM_01", create=True)
    block.add_new(0x39, "IS", [1000001400, 8, 0, 0])
    assert instance_b_value(ds) == 1400
    other = base_dataset(MR_STORAGE)
    other.private_block(0x0043, "SOMEONE_ELSE", create=True).add_new(0x39, "IS", [1400, 0, 0, 0])
    assert instance_b_value(other) is None


# --------------------------------------------------------------------------- #
# 3. MP2RAGE
# --------------------------------------------------------------------------- #


def test_bids_mp2rage_images_are_typed_apart(tmp_path: Path) -> None:
    """LEMON: only the uniform image (acq-mp2rage_T1w / UNIT1) is a T1."""
    anat = tmp_path / "bids" / "sub-01" / "ses-01" / "anat"
    for name in (
        "sub-01_ses-01_acq-mp2rage_T1w",
        "sub-01_ses-01_acq-mp2rage_T1map",
        "sub-01_ses-01_inv-1_MP2RAGE",
        "sub-01_ses-01_inv-2_MP2RAGE",
        "sub-01_ses-01_UNIT1",
        "sub-01_ses-01_T2map",
    ):
        # The protocol's "t1" in every description must not turn them into T1s.
        write_nifti(anat / f"{name}.nii.gz", sidecar={"SeriesDescription": "t1_mp2rage_sag"})
    frame = build_series_index(tmp_path / "bids").frame
    names = frame["bids_entities"] + "_" + frame["bids_suffix"]
    labels = dict(zip(names, frame["sequence"], strict=True))
    assert labels == {
        "ses-01_acq-mp2rage_T1w": "T1",
        "ses-01_acq-mp2rage_T1map": "T1map",
        "ses-01_inv-1_MP2RAGE": "MP2RAGE_INV1",
        "ses-01_inv-2_MP2RAGE": "MP2RAGE_INV2",
        "ses-01_UNIT1": "T1",
        "ses-01_T2map": "other",
    }
    assert where(frame, "sequence", "T1map")["is_derived"].tolist() == [True]


def test_dicom_mp2rage_names_and_image_type() -> None:
    """Siemens MP2RAGE series descriptions and the T1 MAP ImageType."""

    def label(description: str, image_type: tuple[str, ...] = ()) -> str:
        params = AcquisitionParams(image_type=image_type)
        return classify_sequence([("description", description)], params=params).label

    assert label("mp2rage_sag_p3_1mm_INV1") == "MP2RAGE_INV1"
    assert label("t1_mp2rage_sag_INV2") == "MP2RAGE_INV2"
    assert label("mp2rage_sag_UNI_Images") == "T1"
    assert label("t1_mp2rage_sag_UNI-DEN") == "T1"
    assert label("mp2rage_sag_T1_Images") == "T1map"
    assert label("t1_mp2rage", ("DERIVED", "PRIMARY", "T1 MAP", "ND")) == "T1map"
    assert label("T1map_MOLLI") == "T1map"
    assert label("t1_mprage_sag") == "T1"


# --------------------------------------------------------------------------- #
# 4. A gradient echo named T2
# --------------------------------------------------------------------------- #


def test_gradient_echo_named_t2_is_not_a_plain_t2() -> None:
    """ACRIN 865 'BILAT T2 GRE': uncertain with a reason; a long-TE GRE is T2*."""
    short = classify_sequence(
        [("description", "BILAT T2 GRE")],
        modality="MR",
        params=AcquisitionParams(tr_ms=6.752, te_ms=2.292, scanning_sequence="GR"),
    )
    assert (short.label, short.confidence) == ("T2", "low")
    assert ", but a gradient echo (ScanningSequence GR" in short.evidence
    assert "not T2-weighted" in short.evidence
    long_te = classify_sequence(
        [("description", "AX T2 GRE")],
        modality="MR",
        params=AcquisitionParams(tr_ms=650, te_ms=20, scanning_sequence="GR"),
    )
    assert long_te.label == "T2star"
    # A spin-echo name wins over a stray GR (Siemens position displays).
    tse = classify_sequence(
        [("description", "PosDisp: T2 tse AXIALS 3")],
        modality="MR",
        params=AcquisitionParams(tr_ms=20, te_ms=5, scanning_sequence="GR"),
    )
    assert (tse.label, tse.confidence) == ("T2", "high")
    spin = classify_sequence(
        [("description", "T2 axialTSE")],
        modality="MR",
        params=AcquisitionParams(tr_ms=4000, te_ms=76, scanning_sequence="SE"),
    )
    assert (spin.label, spin.confidence) == ("T2", "high")


# --------------------------------------------------------------------------- #
# 5. Coverage facts
# --------------------------------------------------------------------------- #


def test_lung_base_series_has_a_small_head_foot_share(tmp_path: Path) -> None:
    """CPTAC C3N-00957: 'LUNG 3.0 B70f' in an abdominal study covers the lung bases only."""
    root = tmp_path / "ct"
    common: dict[str, str] = {
        "patient": "C3N-00957",
        "study_uid": "1.4.1",
        "study_description": "CT ABD",
    }
    _stack(
        root / "venous",
        description="Venous 3.0 I40f",
        time="161853",
        n=100,
        number=8,
        BodyPartExamined="ABDOMEN",
        ConvolutionKernel="I40f",
        **common,  # type: ignore[arg-type]  # the three text keywords of _stack
    )
    _stack(
        root / "lung",
        description="LUNG 3.0 B70f",
        time="161900",
        n=25,
        number=5,
        BodyPartExamined="ABDOMEN",
        ConvolutionKernel="B70f",
        **common,  # type: ignore[arg-type]  # the three text keywords of _stack
    )
    frame = build_series_index(root).frame.set_index("series_description")
    lung, venous = frame.loc["LUNG 3.0 B70f"], frame.loc["Venous 3.0 I40f"]
    assert lung["kernel"] == "B70f"
    assert lung["body_part"] == "ABDOMEN"
    assert lung["study_description"] == "CT ABD"
    assert (lung["z_max_mm"], venous["z_max_mm"]) == (0.0, 0.0)
    assert lung["z_min_mm"] == -72.0
    assert lung["z_coverage_share"] == 0.24
    assert venous["z_coverage_share"] == 1.0


# --------------------------------------------------------------------------- #
# 6. BIDS entities
# --------------------------------------------------------------------------- #


def test_bids_run_acq_and_ses_are_columns(tmp_path: Path) -> None:
    """MSC: 'take run-01' is a filter on the run column, leading zeros ignored."""
    anat = tmp_path / "bids" / "sub-MSC01" / "ses-struct01" / "anat"
    for run in ("01", "02"):
        write_nifti(anat / f"sub-MSC01_ses-struct01_run-{run}_T1w.nii.gz")
        write_nifti(anat / f"sub-MSC01_ses-struct01_acq-sagittal_run-{run}_veno.nii.gz")
    (tmp_path / "bids" / "dataset_description.json").write_text(json.dumps({"Name": "msc"}))
    out = tmp_path / "work"
    index_dataset(tmp_path / "bids", out)
    from medmcp_cohort.engine.dataset_query import load_index

    frame = load_index(out)
    assert sorted(frame["run"]) == ["01", "01", "02", "02"]
    assert set(frame["ses"]) == {"struct01"}
    assert sorted(frame["acq"]) == ["", "", "sagittal", "sagittal"]
    first = select_from_index(frame, {"run": ["1"], "sequence": ["T1"]}).selected
    assert [Path(p).name for p in first["path"]] == ["sub-MSC01_ses-struct01_run-01_T1w.nii.gz"]
    assert query_index(frame, {"run": "run-01"}).n_series == 2
    assert query_index(frame, {"acq": "sagittal", "run": "2"}).n_series == 1
    assert query_index(frame, {"bids_entities": "acq-sagittal"}).n_series == 2


def test_bids_acq_plane_against_the_geometry_is_flagged(tmp_path: Path) -> None:
    """MSC02 ses-struct02: acq-coronal whose affine is sagittal keeps the header plane, flagged."""
    anat = tmp_path / "bids" / "sub-MSC02" / "ses-struct02" / "anat"
    write_nifti(anat / "sub-MSC02_ses-struct02_acq-coronal_run-01_veno.nii.gz", zooms=(1, 1, 3))
    write_nifti(anat / "sub-MSC02_ses-struct02_acq-axial_run-01_veno.nii.gz", zooms=(1, 1, 3))
    frame = build_series_index(tmp_path / "bids").frame.set_index("acq")
    coronal, axial = frame.loc["coronal"], frame.loc["axial"]
    assert coronal["plane"] == "axial"
    assert "but the BIDS name says acq-coronal (coronal)" in coronal["plane_evidence"]
    assert "plane conflict" in coronal["problems"]
    assert "plane conflict" not in axial["problems"]


def test_studies_of_one_sitting_on_one_scanner_are_one_exam(tmp_path: Path) -> None:
    """UPENN-GBM: studies minutes apart on one scanner are one exam; 48 minutes is not."""
    root = tmp_path / "upenn"
    for uid, description, time in (
        ("1.3.1", "BRAIN^SPECTROSCOPY", "083325"),
        ("1.3.2", "BRAIN^ROUTINE", "084500"),
    ):
        _stack(
            root / uid,
            patient="UPENN-3",
            study_uid=uid,
            study_description=description,
            description="T1",
            time=time,
            n=20,
            number=1,
            modality="MR",
            Manufacturer="SIEMENS",
            ManufacturerModelName="TrioTim",
        )
    frame = build_series_index(root).frame
    assert frame["session_id"].nunique() == 1
    assert set(frame["study_relation"]) == {"same exam"}
    assert frame["problems"].str.contains("one sitting on one scanner").all()

    root = tmp_path / "cptac"
    for uid, description, time in (("1.2.1", "CT ABD", "112855"), ("1.2.2", "CT CHEST", "121635")):
        _stack(
            root / uid,
            patient="C3L-03743",
            study_uid=uid,
            study_description=description,
            description="AX",
            time=time,
            n=20,
            number=1,
            Manufacturer="SIEMENS",
            ManufacturerModelName="TrioTim",
        )
    assert build_series_index(root).frame["session_id"].nunique() == 2
