"""BIDS variants."""

from __future__ import annotations

from tests.layouts.builders import T1, Tree
from tests.layouts.evaluate import Variant

GROUP = "BIDS"

T1W: dict[str, object] = {
    "Modality": "MR",
    "SeriesDescription": "t1_mprage_sag_p2_iso",
    "RepetitionTime": 2.3,
    "EchoTime": 0.00298,
    "InversionTime": 0.9,
    "MRAcquisitionType": "3D",
    "Manufacturer": "Siemens",
    "MagneticFieldStrength": 3,
}
FLAIR: dict[str, object] = {
    "Modality": "MR",
    "SeriesDescription": "t2_tirm_tra_dark-fluid",
    "RepetitionTime": 9.0,
    "EchoTime": 0.081,
    "InversionTime": 2.5,
    "MRAcquisitionType": "2D",
}
BOLD: dict[str, object] = {"TaskName": "rest", "RepetitionTime": 2.0, "EchoTime": 0.03}
_RAW = {"is_derived": False, "object_kind": "image", "plane": "axial"}


def description(t: Tree, name: str = "Corpus BIDS") -> None:
    """dataset_description.json."""
    t.json("dataset_description.json", {"Name": name, "BIDSVersion": "1.9.0"})


def bids_visit(
    t: Tree,
    sub: str,
    ses: str | None,
    *,
    date: str = "",
    order: int = 1,
    sidecar_date: str | None = None,
    bold: bool = False,
    sidecars: bool = True,
) -> None:
    """T1w + FLAIR (+ rest BOLD) of one subject and session."""
    folder = f"{sub}/{ses}" if ses else sub
    prefix = f"{sub}_{ses}" if ses else sub
    extra: dict[str, object] = {}
    if sidecar_date:
        extra["AcquisitionDateTime"] = sidecar_date
    visit = ses or "1"
    entries: list[tuple[str, dict[str, object], dict[str, object], tuple[int, ...]]] = [
        ("anat", {**T1W, **extra}, {"sequence": "T1"}, (4, 4, 4)),
        ("anat", {**FLAIR, **extra}, {"sequence": "FLAIR"}, (4, 4, 4)),
    ]
    if bold:
        entries.append(("func", {**BOLD, **extra}, {"sequence": "bold"}, (4, 4, 4, 3)))
    for datatype, sidecar, labels, shape in entries:
        suffix = {"T1": "T1w", "FLAIR": "FLAIR", "bold": "task-rest_bold"}[str(labels["sequence"])]
        t.nifti(
            f"{folder}/{datatype}/{prefix}_{suffix}.nii.gz",
            person=sub,
            visit=visit,
            date=date,
            order=order,
            labels={**_RAW, **labels},
            sidecar=sidecar if sidecars else None,
            shape=shape,
            zooms=(1.0, 1.0, 3.0),
        )


def no_sessions(t: Tree) -> None:
    """sub-XX/anat without a ses- level."""
    description(t)
    t.text("participants.tsv", "participant_id\tage\tsex\nsub-01\t34\tF\nsub-02\t51\tM\n")
    bids_visit(t, "sub-01", None, bold=True)
    bids_visit(t, "sub-02", None, bold=True)


def sidecar_dates(t: Tree) -> None:
    """Sessions dated by AcquisitionDateTime in the sidecars (dcm2niix, not anonymised)."""
    description(t)
    bids_visit(t, "sub-01", "ses-01", date="2022-01-10", sidecar_date="2022-01-10T08:12:00")
    bids_visit(
        t, "sub-01", "ses-02", date="2022-07-11", order=2, sidecar_date="2022-07-11T09:00:00"
    )


def sessions_tsv(t: Tree) -> None:
    """Dates only in sub-XX_sessions.tsv (acq_time)."""
    description(t)
    t.text(
        "sub-01/sub-01_sessions.tsv",
        "session_id\tacq_time\nses-01\t2021-03-04T10:00:00\nses-02\t2021-09-02T11:30:00\n",
    )
    bids_visit(t, "sub-01", "ses-01", date="2021-03-04")
    bids_visit(t, "sub-01", "ses-02", date="2021-09-02", order=2)


def scans_tsv(t: Tree) -> None:
    """Dates only in scans.tsv; one subject with sessions, one without."""
    description(t)
    bids_visit(t, "sub-01", "ses-01", date="2020-05-05")
    t.text(
        "sub-01/ses-01/sub-01_ses-01_scans.tsv",
        "filename\tacq_time\n"
        "anat/sub-01_ses-01_T1w.nii.gz\t2020-05-05T08:00:00\n"
        "anat/sub-01_ses-01_FLAIR.nii.gz\t2020-05-05T08:10:00\n",
    )
    bids_visit(t, "sub-02", None, date="2020-06-06")
    t.text(
        "sub-02/sub-02_scans.tsv",
        "filename\tacq_time\n"
        "anat/sub-02_T1w.nii.gz\t2020-06-06T08:00:00\n"
        "anat/sub-02_FLAIR.nii.gz\t2020-06-06T08:10:00\n",
    )


def inheritance(t: Tree) -> None:
    """Sidecar fields inherited from dataset-level T1w.json / task-rest_bold.json."""
    description(t)
    t.json("T1w.json", T1W)
    t.json("FLAIR.json", FLAIR)
    t.json("task-rest_bold.json", BOLD)
    t.json("sub-01/sub-01_T1w.json", {"AcquisitionDateTime": "2022-02-02T08:00:00"})
    bids_visit(t, "sub-01", None, bold=True, sidecars=False)
    for truth in t.truths:
        if truth.labels.get("sequence") == "T1":
            truth.labels.update({"tr_ms": 2300.0, "field_strength_t": 3.0})
        if truth.labels.get("sequence") == "bold":
            truth.labels.update({"tr_ms": 2000.0})
        # The subject-level sidecar dates the T1w below it, and with one session
        # per subject that date is the visit's.
        truth.date = "2022-02-02"


def derivatives(t: Tree) -> None:
    """derivatives/ (fMRIPrep, lesion masks, FreeSurfer) next to the raw data."""
    description(t)
    bids_visit(t, "sub-01", None)
    bids_visit(t, "sub-02", None)
    t.json(
        "derivatives/fmriprep/dataset_description.json",
        {"Name": "fMRIPrep", "DatasetType": "derivative"},
    )
    for rel, person in (
        ("derivatives/fmriprep/sub-01/anat/sub-01_desc-preproc_T1w.nii.gz", "sub-01"),
        (
            "derivatives/fmriprep/sub-01/anat/sub-01_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz",
            "sub-01",
        ),
        ("derivatives/lesions/sub-02/anat/sub-02_label-lesion_mask.nii.gz", "sub-02"),
        ("derivatives/freesurfer/sub-01/mri/T1.nii.gz", "sub-01"),
    ):
        t.nifti(rel, person=person, visit="1", role="absent")


def participants_extra(t: Tree) -> None:
    """participants.tsv with extra columns and spelled-out sex."""
    description(t)
    t.text(
        "participants.tsv",
        "participant_id\tage\tsex\tgroup\tdiagnosis\thandedness\tedss\n"
        "sub-01\t34\tfemale\tpatient\tRRMS\tright\t2.5\n"
        "sub-02\t51\tmale\tcontrol\tn/a\tleft\tn/a\n",
    )
    t.json("participants.json", {"edss": {"Description": "Expanded Disability Status Scale"}})
    bids_visit(t, "sub-01", None)
    bids_visit(t, "sub-02", None)
    for truth in t.truths:
        truth.labels.update(
            {"sex": "F", "age_at_scan": 34.0}
            if truth.person == "sub-01"
            else {"sex": "M", "age_at_scan": 51.0}
        )


def entities(t: Tree) -> None:
    """run-, acq-, rec-, ce-, dir- entities."""
    description(t)
    files: list[tuple[str, dict[str, object], dict[str, object]]] = [
        ("anat/sub-01_acq-mprage_run-1_T1w", T1W, {"sequence": "T1", "contrast": "unknown"}),
        ("anat/sub-01_acq-mprage_run-2_T1w", T1W, {"sequence": "T1", "contrast": "unknown"}),
        ("anat/sub-01_ce-gadolinium_acq-mprage_T1w", T1W, {"sequence": "T1", "contrast": "yes"}),
        ("anat/sub-01_rec-norm_acq-mprage_T1w", T1W, {"sequence": "T1"}),
        ("anat/sub-01_acq-tse_T2w", {"SeriesDescription": "t2_tse_tra"}, {"sequence": "T2"}),
        ("anat/sub-01_acq-highres_FLAIR", FLAIR, {"sequence": "FLAIR"}),
        ("dwi/sub-01_dir-AP_dwi", {"SeriesDescription": "ep2d_diff"}, {"sequence": "DWI"}),
    ]
    for stem, sidecar, labels in files:
        t.nifti(
            f"sub-01/{stem}.nii.gz",
            person="sub-01",
            visit="1",
            labels={"is_derived": False, "object_kind": "image", **labels},
            sidecar=sidecar,
        )


def bidsignore(t: Tree) -> None:
    """.bidsignore'd extra data and QA maps."""
    description(t)
    t.text(".bidsignore", "extra_data/\nsub-*/ses-*/qa/\n")
    bids_visit(t, "sub-01", "ses-01")
    t.nifti("extra_data/phantom_2023.nii.gz", person="phantom", visit="1", role="absent")
    t.text("extra_data/notes.txt", "phantom scan for QA\n")
    t.nifti(
        "sub-01/ses-01/qa/sub-01_ses-01_snr.nii.gz", person="sub-01", visit="ses-01", role="absent"
    )


def sourcedata(t: Tree) -> None:
    """sourcedata/ holding the original DICOMs of the converted sessions."""
    description(t)
    bids_visit(t, "sub-01", "ses-01")
    bids_visit(t, "sub-02", "ses-01")
    for sub, patient in (("sub-01", "MS0231"), ("sub-02", "MS0232")):
        t.dicom_series(
            f"sourcedata/{sub}/ses-01/dicom/t1_mprage",
            key=f"{sub} source DICOM",
            person=sub,
            visit="ses-01",
            date="",
            preset=T1,
            patient_id=patient,
            study_date="20220101",
            role="absent",
        )


VARIANTS: list[Variant] = [
    Variant("bids_no_sessions", GROUP, "no ses- level", no_sessions),
    Variant(
        "bids_sidecar_dates",
        GROUP,
        "dates in sidecar AcquisitionDateTime",
        sidecar_dates,
        order=True,
    ),
    Variant(
        "bids_sessions_tsv", GROUP, "dates only in sessions.tsv acq_time", sessions_tsv, order=True
    ),
    Variant("bids_scans_tsv", GROUP, "dates only in scans.tsv (with and without ses-)", scans_tsv),
    Variant(
        "bids_sidecar_inheritance",
        GROUP,
        "dataset-level T1w.json / task-rest_bold.json inherited",
        inheritance,
        findings_absent=frozenset({"image_without_sidecar", "sidecar_without_image"}),
    ),
    Variant(
        "bids_derivatives",
        GROUP,
        "derivatives/ next to raw (fMRIPrep, masks, FreeSurfer)",
        derivatives,
    ),
    Variant(
        "bids_participants_extra", GROUP, "participants.tsv with extra columns", participants_extra
    ),
    Variant(
        "bids_entities",
        GROUP,
        "run-/acq-/rec-/ce-/dir- entities",
        entities,
        select=(({"sequence": ["T1"], "contrast": "yes"}, 1),),
    ),
    Variant("bids_bidsignore", GROUP, ".bidsignore'd extra data and QA maps", bidsignore),
    Variant("bids_sourcedata", GROUP, "sourcedata/ with the original DICOMs", sourcedata),
]
