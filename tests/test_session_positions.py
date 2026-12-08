"""``session_index`` "first" / "last": each subject's own first and last session."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from medmcp_cohort.tools.dataset import index_dataset, select_series
from tests.dataset_fixtures import write_nifti


def _tree(root: Path) -> Path:
    """Three subjects: undated sessions, dates against the labels, one session.

    sub-A has three undated sessions; sub-B two dated sessions whose labels run
    against the dates; sub-C one session.
    """
    root.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "positions"}))
    for session in ("ses-1", "ses-2", "ses-3"):
        write_nifti(root / "sub-A" / session / "anat" / f"sub-A_{session}_T1w.nii.gz")
    for session, day in (("ses-1", "2021-03-01"), ("ses-2", "2020-01-15")):
        write_nifti(
            root / "sub-B" / session / "anat" / f"sub-B_{session}_T1w.nii.gz",
            sidecar={"AcquisitionDateTime": f"{day}T10:00:00"},
        )
    write_nifti(root / "sub-C" / "ses-1" / "anat" / "sub-C_ses-1_T1w.nii.gz")
    return root


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """The indexed tree."""
    root = _tree(tmp_path / "bids")
    index_dataset(root)
    return root


def _picked(result: dict[str, object]) -> dict[tuple[str, str], str]:
    frame = pd.read_csv(str(result["selection_path"]), dtype=str, keep_default_na=False)
    return {
        (row["subject_id"], row["session_id"]): row["session_position"]
        for row in frame.to_dict("records")
    }


def test_first_and_last_per_subject(dataset: Path) -> None:
    """Dated subjects follow their dates, undated ones their session labels."""
    result = select_series(dataset, {"sequence": ["T1"], "session_index": ["first", "last"]})
    assert _picked(dict(result)) == {
        ("sub-A", "ses-1"): "first",
        ("sub-A", "ses-3"): "last",
        # ses-2 is the earlier date, so it is sub-B's first session.
        ("sub-B", "ses-2"): "first",
        ("sub-B", "ses-1"): "last",
        ("sub-C", "ses-1"): "first+last",
    }
    order = str(result["session_order"])
    assert "1 subject(s) by session date" in order
    assert "2 subject(s) by session label" in order
    assert "1 subject(s) have only one session" in order
    assert order in result["summary"]


def test_last_only_and_mixed_with_numbers(dataset: Path) -> None:
    """``last`` alone, and a number next to a position, select the union."""
    last = select_series(dataset, {"session_index": ["last"]}, name="last")
    assert set(_picked(dict(last))) == {("sub-A", "ses-3"), ("sub-B", "ses-1"), ("sub-C", "ses-1")}
    mixed = select_series(dataset, {"session_index": [2, "last"]}, name="mixed")
    assert set(_picked(dict(mixed))) == {
        ("sub-A", "ses-2"),
        ("sub-A", "ses-3"),
        ("sub-B", "ses-1"),
        ("sub-C", "ses-1"),
    }


def test_numbers_only_add_no_position_column(dataset: Path) -> None:
    """Plain session numbers work as before: no ``session_position`` column."""
    result = select_series(dataset, {"session_index": [1]})
    frame = pd.read_csv(result["selection_path"], dtype=str)
    assert "session_position" not in frame.columns
    assert "session_order" in result


def test_invalid_position_names_the_valid_ones(dataset: Path) -> None:
    """Anything but a number, 'first' or 'last' fails with the valid values."""
    with pytest.raises(ValueError, match="'first' / 'last'"):
        select_series(dataset, {"session_index": ["middle"]})  # type: ignore[list-item]
