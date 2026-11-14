"""Sessions set aside by review_selection: radiograph-only sessions and repository copies."""

from __future__ import annotations

import pandas as pd

from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS
from medmcp_cohort.engine.review import build_review
from medmcp_cohort.engine.session_copies import no_cross_sectional_units, repository_copies
from tests.test_review import series


def frame_of(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Index rows as load_index would give them (strings)."""
    return pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).astype(str).replace("nan", "")


def dwi(**values: object) -> dict[str, object]:
    """A DICOM DWI series with an acquisition time and a PatientID."""
    base: dict[str, object] = {
        "description": "Ax DWI TENSOR R2",
        "number": 4,
        "sequence": "DWI",
        "acquisition_time": "10:00:00",
        "header_patient_id": "P01",
    }
    base.update(values)
    return series(**base)  # pyright: ignore[reportArgumentType]


def converted(**values: object) -> dict[str, object]:
    """The dcm2niix Ref/ NIfTI of the DICOM above: no UID, no PatientID, no date."""
    base: dict[str, object] = {
        "subject": "dcm_qa_ge/Ref",
        "session": "1",
        "collection": "dcm_qa_ge",
        "input_kind": "nifti",
        "series_uid": "",
        "header_patient_id": "",
        "n_slices": 2,
        "matrix": "64x64",
        "center_mm": "4;5;-18",
        "acquisition_time": "10:04:30",
    }
    base.update(values)
    return dwi(**base)


def test_radiograph_only_session_is_set_aside_not_missing() -> None:
    """A CR-only session has no MR role to miss (U3: CMB-MML radiograph visits)."""
    mr = series("P01", "2020-01-01", description="Sag T2", sequence="T2", plane="sagittal")
    xr = series("P02", "2020-02-01", description="L-SPINE AP", sequence="XR", modality="CR")
    index = frame_of([mr, xr])
    scope = {("", "P01", "2020-01-01"): 1, ("", "P02", "2020-02-01"): 1}
    review = build_review(frame_of([mr]), ["T2@sagittal"], scope=scope, index_frame=index)
    assert [row.unit[1] for row in review.rows] == ["P01"]
    assert review.counts()["missing"] == 0
    (aside,) = review.set_aside
    assert aside.kind == "no_cross_sectional"
    assert aside.unit == ("", "P02", "2020-02-01")
    assert "only CR" in aside.reason
    assert no_cross_sectional_units(index) == {("", "P02", "2020-02-01")}


def test_a_session_with_mr_and_radiographs_without_the_role_stays_missing() -> None:
    """An MR session without the role is still missing it, radiographs or not."""
    mr = series("P01", "2020-01-01", description="Ax T1")
    xr = series("P01", "2020-01-01", description="CHEST PA", sequence="XR", modality="CR")
    index = frame_of([mr, xr])
    review = build_review(
        frame_of([]), ["T2"], scope={("", "P01", "2020-01-01"): 1}, index_frame=index
    )
    assert review.counts()["missing"] == 1
    assert review.set_aside == []


def test_converted_copy_session_counts_once_under_the_dicom_original() -> None:
    """dcm_qa Ref/ NIfTI next to its In/ DICOM is one session, the DICOM one (U9)."""
    original = dwi()
    t1 = series(description="3D Ax T1", number=5, acquisition_time="10:06:56")
    copy = converted()
    copy_t1 = converted(
        description="3D Ax T1", number=5, sequence="T1", acquisition_time="10:06:56"
    )
    index = frame_of([original, t1, copy, copy_t1])
    assert repository_copies(index) == {
        ("dcm_qa_ge", "dcm_qa_ge/Ref", "1"): [("", "P01", "2020-01-01")]
    }
    scope = {("", "P01", "2020-01-01"): 1, ("dcm_qa_ge", "dcm_qa_ge/Ref", "1"): 1}
    review = build_review(frame_of([original, copy]), ["DWI"], scope=scope, index_frame=index)
    assert [row.unit[1] for row in review.rows] == ["P01"]
    assert review.rows[0].status == "ok"
    (aside,) = review.set_aside
    assert aside.kind == "repository_copy"
    assert aside.copy_of == [("", "P01", "2020-01-01")]


def test_a_session_with_one_series_of_its_own_is_not_a_copy() -> None:
    """One unmatched series keeps the whole session."""
    index = frame_of([dwi(), converted(), converted(description="Sag FLAIR", number=9)])
    assert repository_copies(index) == {}


def test_same_series_uid_in_two_sessions_is_a_copy() -> None:
    """One SeriesInstanceUID stored under two subject labels counts once."""
    original = series("P01", "2020-01-01", series_uid="1.2.9")
    again = series("P01-export", "2020-01-01", series_uid="1.2.9", input_kind="dicom")
    assert repository_copies(frame_of([original, again])) == {
        ("", "P01-export", "2020-01-01"): [("", "P01", "2020-01-01")]
    }


def test_visits_and_chance_matches_are_not_copies() -> None:
    """Visits, blanked times, other patients, other days and repeats stay apart."""
    # Two visits of one subject with the same protocol at the same time of day.
    visit_1 = dwi(subject="sub-01", session="ses-01", input_kind="bids", series_uid="")
    visit_2 = dwi(subject="sub-01", session="ses-02", input_kind="bids", series_uid="")
    assert repository_copies(frame_of([visit_1, visit_2])) == {}
    # Blanked acquisition times prove nothing.
    blank_a = dwi(subject="A", acquisition_time="00:00:00", series_uid="")
    blank_b = dwi(subject="B", acquisition_time="00:00:00", series_uid="")
    assert repository_copies(frame_of([blank_a, blank_b])) == {}
    # Different PatientIDs, or different dates, are different people or days.
    other_patient = dwi(subject="B", header_patient_id="P02", series_uid="")
    assert repository_copies(frame_of([dwi(series_uid=""), other_patient])) == {}
    other_day = dwi(subject="C", session_date="2021-05-05", series_uid="")
    assert repository_copies(frame_of([dwi(session_date="2020-01-01"), other_day])) == {}
    # One series at the same time of day on two subjects is chance (ds003999).
    single = converted(subject="sub-29", collection="", acquisition_time="10:00:40")
    assert repository_copies(frame_of([dwi(), single])) == {}
    # Two DICOM copies more than a minute apart are two acquisitions.
    later = dwi(subject="D", header_patient_id="", acquisition_time="10:03:00", series_uid="")
    assert repository_copies(frame_of([dwi(series_uid=""), later])) == {}
