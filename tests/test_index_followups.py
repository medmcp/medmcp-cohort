"""Index follow-ups: sessions timed by their labels."""

from __future__ import annotations

from pathlib import Path

import pytest

from medmcp_cohort.engine.dataset_index import (
    build_series_index,
    col,
    session_label_time,
)
from medmcp_cohort.engine.dataset_query import load_index, summarize_index
from tests.dataset_fixtures import where, write_nifti, write_series

# --------------------------------------------------------------------------- #
# Session labels with a time but no date
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("label", "unit", "amount", "repeat"),
    [
        ("week-012", "week", 12.0, 0),
        ("week-000-2", "week", 0.0, 2),
        ("ses-week-4", "week", 4.0, 0),
        ("day-30", "day", 30.0, 0),
        ("month-06", "month", 6.0, 0),
        ("M06", "month", 6.0, 0),
        ("6months", "month", 6.0, 0),
        ("year-1", "year", 1.0, 0),
        ("baseline", "", 0.0, 0),
        ("followup2", "", None, 0),
        ("fu-3", "", None, 0),
    ],
)
def test_session_label_times(label: str, unit: str, amount: float | None, repeat: int) -> None:
    """Week, day, month and year offsets and baseline / follow-up orders are read."""
    found = session_label_time(label)
    assert found is not None
    assert (found.unit, found.amount, found.repeat) == (unit, amount, repeat)


@pytest.mark.parametrize("label", ["ses-01", "2020-01-01", "tp1", "preop", "w2", "T1"])
def test_labels_without_a_time(label: str) -> None:
    """Plain numbers, dates and words name no label time."""
    assert session_label_time(label) is None


def _lumiere_like(root: Path, weeks: dict[str, list[str]]) -> Path:
    for patient, labels in weeks.items():
        for label in labels:
            for sequence in ("T1", "FLAIR"):
                write_nifti(root / patient / label / f"{sequence}.nii.gz")
    return root


def test_week_labels_give_ordered_label_derived_intervals(tmp_path: Path) -> None:
    """LUMIERE-style week-NNN timepoints: ordered by week, days = weeks x 7, marked as labels."""
    root = _lumiere_like(
        tmp_path / "lumiere",
        {
            "Patient-001": ["week-000-1", "week-000-2", "week-044", "week-056"],
            "Patient-002": ["week-003", "week-021", "week-100"],
        },
    )
    frame = build_series_index(root).frame
    sessions = frame.drop_duplicates(["subject_id", "session_id"])
    p2 = where(sessions, "subject_id", "Patient-002")
    assert list(p2["session_id"]) == ["week-003", "week-021", "week-100"]
    assert list(p2["days_since_first_session"]) == [0, 126, 679]
    assert set(sessions["days_basis"]) == {"label_weeks"}
    assert set(sessions["session_date"]) == {""}

    frame.to_csv(tmp_path / "index.csv", index=False)
    facts = summarize_index(load_index(tmp_path / "index.csv")).facts
    assert facts["intervals_available"] is True
    assert facts["interval_basis"] == {"label_weeks": 5}
    assert facts["interval_label_unit"] == "week"
    # Patient-001: 0, 44, 12 weeks; Patient-002: 18, 79 weeks.
    assert facts["interval_in_label_unit_all_consecutive"]["median"] == 18.0
    assert facts["interval_in_label_unit_excluding_zero"]["n"] == 4
    assert facts["n_zero_intervals"] == 1
    assert facts["followup_in_label_unit"] == {
        "n": 2,
        "mean": 76.5,
        "median": 76.5,
        "min": 56.0,
        "max": 97.0,
    }
    assert "DERIVED FROM SESSION LABELS" in facts["interval_note"]
    assert "derived from the labels, not from dates" in facts["dates"]["note"]


def test_month_labels_use_30_44_days_and_order_labels_give_no_days(tmp_path: Path) -> None:
    """Months count 30.44 days; baseline / followupN orders sessions without inventing days."""
    root = tmp_path / "data"
    for label in ("M12", "baseline", "M06"):
        write_nifti(root / "sub01" / label / "T1.nii.gz")
    for label in ("followup2", "baseline", "followup1"):
        write_nifti(root / "sub02" / label / "T1.nii.gz")
    frame = build_series_index(root).frame
    sub01 = where(frame, "subject_id", "sub01")
    assert list(sub01["session_id"]) == ["baseline", "M06", "M12"]
    assert list(sub01["days_since_first_session"]) == [0, 183, 365]
    assert set(sub01["days_basis"]) == {"label_months"}
    sub02 = where(frame, "subject_id", "sub02")
    assert list(sub02["session_id"]) == ["baseline", "followup1", "followup2"]
    assert col(sub02, "days_since_first_session").isna().all()
    assert set(sub02["days_basis"]) == {""}


def test_dated_sessions_keep_date_basis(tmp_path: Path) -> None:
    """A subject with dates is timed by its dates, never by its labels."""
    root = tmp_path / "dicom"
    write_series(root / "a", patient="P1", study_date="20200101", description="T1")
    write_series(root / "b", patient="P1", study_date="20200131", description="T1")
    frame = build_series_index(root).frame
    assert list(frame["days_since_first_session"]) == [0, 30]
    assert set(frame["days_basis"]) == {"date"}
