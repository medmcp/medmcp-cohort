"""Focused tests for the gaps the layout-robustness corpus found (tests/layouts/).

Visit-date folders in every common format, shared PatientIDs, BIDS hygiene and
sidecar inheritance, shifted dates before 1926, and the reporting of damaged
files. Each test builds the smallest tree that shows one rule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from medmcp_cohort.engine.dataset_index import (
    build_series_index,
    col,
    is_date_label,
    rows,
    session_label_date,
)
from medmcp_cohort.tools.dataset import check_dataset, index_dataset
from tests.dataset_fixtures import write_nifti, write_series


def _findings(root: Path, tmp_path: Path, **options: object) -> pd.DataFrame:
    """Index *root* into a work folder and return check_dataset's findings."""
    out = tmp_path / "work"
    index_dataset(root, out)
    result = check_dataset(out, **options)  # type: ignore[arg-type]
    return pd.read_csv(result["discrepancies_path"], keep_default_na=False)


def _kind(findings: pd.DataFrame, kind: str) -> pd.DataFrame:
    return cast("pd.DataFrame", findings[findings["kind"] == kind])


# --------------------------------------------------------------------------- #
# Visit folders named by dates
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("label", "iso"),
    [
        ("15.01.2021", "2021-01-15"),
        ("5.1.2021", "2021-01-05"),
        ("2021_01_15", "2021-01-15"),
        ("2021.01.15", "2021-01-15"),
        ("2021-01-15", "2021-01-15"),
        ("2021-01-15 MRT Kopf", "2021-01-15"),
        ("2021-01-15T14:30:00", "2021-01-15"),
        ("ses-2021-01-15", "2021-01-15"),
        ("visit_15.01.2021", "2021-01-15"),
        ("20210115", "2021-01-15"),
        ("20210115_143000", "2021-01-15"),
        ("15-01-2021", "2021-01-15"),
        ("2161-03-02", "2161-03-02"),
    ],
)
def test_date_labels_in_every_common_format(label: str, iso: str) -> None:
    """One recogniser reads every common way to write a visit date in a folder name."""
    assert is_date_label(label)
    parsed, note = session_label_date(label)
    assert parsed is not None and parsed.isoformat() == iso
    assert note == ""


@pytest.mark.parametrize(
    "label",
    [
        "V1",
        "MSB-0231",
        "2021-01_15",
        "2021-01-150",
        "1.2.840.10008",
        "123456789",
        "ses-2018",
        "T1_2021",
        "0001.02.03",
    ],
)
def test_labels_that_are_not_dates(label: str) -> None:
    """Mixed separators, glued digits, UIDs and plain ids are not dates."""
    assert not is_date_label(label)
    assert session_label_date(label) == (None, "")


@pytest.mark.parametrize(
    ("label", "reason"),
    [("31.02.2021", "day 31"), ("2021_13_01", "month 13"), ("2021-04-31 MRT", "day 31")],
)
def test_impossible_date_labels_are_noted(label: str, reason: str) -> None:
    """A date-shaped label that is no real date stays a visit folder without a date."""
    assert is_date_label(label)
    parsed, note = session_label_date(label)
    assert parsed is None
    assert reason in note and "invalid date in session label" in note


@pytest.mark.parametrize(
    ("visits", "subject"),
    [
        (("15.01.2021", "20.07.2021"), "MSB-0231"),
        (("2021_01_15", "2021_07_20"), "P001"),
        (("2021-01-15 MRT Kopf", "2021-07-20 MRT Kopf"), "Mueller"),
        (("ses-2021-01-15", "ses-2021-07-20"), "MSB-0231"),
    ],
)
def test_date_folders_are_dated_visits(
    tmp_path: Path, visits: tuple[str, str], subject: str
) -> None:
    """Each date folder is a dated visit of the folder above it, never a subject."""
    for visit in visits:
        write_nifti(tmp_path / "data" / subject / visit / "T1.nii.gz", zooms=(1.0, 1.0, 3.0))
    frame = build_series_index(tmp_path / "data").frame
    assert set(frame["subject_id"]) == {subject}
    assert list(frame.sort_values("session_index")["session_date"]) == ["2021-01-15", "2021-07-20"]
    assert list(frame.sort_values("session_index")["days_since_first_session"]) == [0, 186]


def test_date_folder_with_a_subfolder_below(tmp_path: Path) -> None:
    """``MSB-0231/15.01.2021/nifti/T1.nii.gz``: the subject sits above the visit date."""
    write_nifti(tmp_path / "d" / "MSB-0231" / "15.01.2021" / "nifti" / "T1.nii.gz")
    frame = build_series_index(tmp_path / "d").frame
    assert (frame.iloc[0]["subject_id"], frame.iloc[0]["session_id"]) == ("MSB-0231", "15.01.2021")
    assert frame.iloc[0]["session_date"] == "2021-01-15"


def test_invalid_date_folder_is_an_undated_visit(tmp_path: Path) -> None:
    """``31.02.2021`` is still a visit folder; it has no date and a note says why."""
    write_nifti(tmp_path / "d" / "P001" / "31.02.2021" / "T1.nii.gz")
    write_nifti(tmp_path / "d" / "P001" / "20.07.2021" / "T1.nii.gz")
    frame = build_series_index(tmp_path / "d").frame
    bad = rows(frame, col(frame, "session_id") == "31.02.2021").iloc[0]
    assert bad["subject_id"] == "P001"
    assert bad["session_date"] == ""
    assert "invalid date in session label '31.02.2021' (day 31" in bad["problems"]


# --------------------------------------------------------------------------- #
# Shifted dates before 1926
# --------------------------------------------------------------------------- #


def _dicom_visits(root: Path, visits: dict[str, list[str]]) -> None:
    for patient, dates in visits.items():
        for number, day in enumerate(dates):
            write_series(
                root / patient / day,
                patient=patient,
                study_date=day,
                description="t1_mprage",
                study_uid=f"1.2.{patient[-1]}.{number}",
            )


def test_shifted_early_timelines_are_kept(tmp_path: Path) -> None:
    """Two or more distinct 1910s dates of one subject are a shifted timeline."""
    _dicom_visits(tmp_path, {"P001": ["19121101", "19120501"], "P002": ["20190101"]})
    frame = build_series_index(tmp_path).frame
    first = rows(frame, col(frame, "subject_id") == "P001").sort_values("session_index")
    assert list(first["session_date"]) == ["1912-05-01", "1912-11-01"]
    assert list(first["days_since_first_session"]) == [0, 184]
    assert not frame["problems"].str.contains("placeholder").any()


def test_consistently_shifted_dataset_keeps_lone_dates(tmp_path: Path) -> None:
    """When every date lies in 1930 or before, the whole dataset is shifted."""
    _dicom_visits(tmp_path, {"P001": ["19120501"], "P002": ["19210303"]})
    frame = build_series_index(tmp_path).frame
    assert sorted(frame["session_date"]) == ["1912-05-01", "1921-03-03"]


def test_lone_early_date_next_to_real_dates_is_a_placeholder(tmp_path: Path) -> None:
    """A single 1901 date in a dataset of 2019 visits is not a shifted visit."""
    _dicom_visits(tmp_path, {"P001": ["19010101"], "P002": ["20190101", "20190601"]})
    frame = build_series_index(tmp_path).frame
    lone = rows(frame, col(frame, "subject_id") == "P001").iloc[0]
    assert lone["session_date"] == ""
    assert lone["session_id"] == "1.2.1.0"
    assert "placeholder date 1901-01-01 ignored" in lone["problems"]


def test_placeholder_values_stay_placeholders_in_shifted_data(tmp_path: Path) -> None:
    """1900-01-01 is a placeholder even next to shifted dates; the others survive."""
    _dicom_visits(tmp_path, {"P001": ["19000101", "19120501", "19121101"]})
    frame = build_series_index(tmp_path).frame
    assert sorted(frame["session_date"]) == ["", "1912-05-01", "1912-11-01"]


def test_dates_of_the_1950s_are_untouched(tmp_path: Path) -> None:
    """UPenn-GBM-like shifted dates (1950s and 60s) next to real ones are plain dates."""
    _dicom_visits(tmp_path, {"P001": ["19530101"], "P002": ["20190101"]})
    frame = build_series_index(tmp_path).frame
    assert sorted(frame["session_date"]) == ["1953-01-01", "2019-01-01"]


# --------------------------------------------------------------------------- #
# Shared PatientIDs
# --------------------------------------------------------------------------- #


def _person(root: Path, folder: str, patient: str, study: str, day: str, **tags: str) -> None:
    write_series(
        root / folder,
        patient=patient,
        study_date=day,
        description="t1_mprage",
        study_uid=study,
        **cast("dict[str, Any]", tags),
    )


def test_placeholder_id_of_two_people_is_split_by_name(tmp_path: Path) -> None:
    """``ANONYMOUS`` with two PatientNames is two subjects and an error finding."""
    root = tmp_path / "d"
    _person(root, "Patient_A/s1", "ANONYMOUS", "1.2.1", "20230301", PatientName="ANON^A")
    _person(root, "Patient_B/s1", "ANONYMOUS", "1.2.2", "20230411", PatientName="ANON^B")
    frame = build_series_index(root).frame
    assert sorted(frame["subject_id"]) == ["ANONYMOUS-p1", "ANONYMOUS-p2"]
    assert frame["problems"].str.contains("shared PatientID 'ANONYMOUS'").all()
    assert not frame["problems"].str.contains("ANON^A", regex=False).any()
    shared = _kind(_findings(root, tmp_path), "shared_patient_id")
    assert len(shared) == 1
    assert shared.iloc[0]["severity"] == "error"
    assert shared.iloc[0]["value_b"] == "PatientName"


def test_placeholder_id_without_names_is_split_by_patient_folder(tmp_path: Path) -> None:
    """``0000`` everywhere, names blank: each top folder holding its own study is a person."""
    root = tmp_path / "d"
    _person(root, "Mueller/s1", "0000", "1.2.1", "20230301")
    _person(root, "Schmidt/s1", "0000", "1.2.2", "20230301")
    frame = build_series_index(root).frame
    assert frame["subject_id"].nunique() == 2
    assert frame["problems"].str.contains("by patient folder").all()


def test_same_person_exported_twice_stays_together(tmp_path: Path) -> None:
    """One real id, the name spelled with a middle name and other case: one person."""
    root = tmp_path / "d"
    _person(root, "a", "MS0231", "1.2.1", "20230301", PatientName="DOE^JOHN")
    _person(root, "b", "MS0231", "1.2.2", "20240301", PatientName="Doe^John^Allan")
    frame = build_series_index(root).frame
    assert set(frame["subject_id"]) == {"MS0231"}
    assert not frame["problems"].str.contains("shared PatientID").any()


def test_real_id_with_two_birth_dates_is_split(tmp_path: Path) -> None:
    """A reused id: same id, different PatientBirthDate."""
    root = tmp_path / "d"
    _person(root, "a", "12345", "1.2.1", "20230301", PatientBirthDate="19600101")
    _person(root, "b", "12345", "1.2.2", "20230302", PatientBirthDate="19810505")
    frame = build_series_index(root).frame
    assert sorted(set(frame["subject_id"])) == ["12345-p1", "12345-p2"]
    assert frame["problems"].str.contains("by PatientBirthDate").all()


def test_real_id_differing_only_in_sex_is_one_subject(tmp_path: Path) -> None:
    """Sex alone does not split a real id; check_dataset reports sex_differs instead."""
    root = tmp_path / "d"
    _person(root, "a", "12345", "1.2.1", "20230301", PatientSex="F")
    _person(root, "b", "12345", "1.2.2", "20240301", PatientSex="M")
    frame = build_series_index(root).frame
    assert set(frame["subject_id"]) == {"12345"}
    assert len(_kind(_findings(root, tmp_path), "sex_differs")) == 1


def test_pseudonym_with_digits_is_not_a_placeholder(tmp_path: Path) -> None:
    """``ANON0042`` in two top folders is one pseudonymised person, not a placeholder."""
    root = tmp_path / "d"
    _person(root, "2019/s1", "ANON0042", "1.2.1", "20190301")
    _person(root, "2020/s1", "ANON0042", "1.2.2", "20200301")
    frame = build_series_index(root).frame
    assert set(frame["subject_id"]) == {"ANON0042"}
