"""The dataset tools move, delete or edit only files they provably wrote themselves.

They tidy up by name (``groups_by_*.csv``, ``key_values_*.csv``,
``<name>_criteria.json`` ...) in a folder the caller chose. A file of the user's
with such a name, or a file of the stack's that the user changed since, stays
where it is, byte for byte.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from medmcp_cohort.engine.dataset_query import StaleIndexError
from medmcp_cohort.engine.index_upkeep import ARCHIVE_DIRNAME, AUTO_REINDEX_ENV
from medmcp_cohort.tools.dataset import (
    check_dataset,
    identify_body_regions,
    index_dataset,
    pixel_second_opinion,
    query_index,
    select_series,
    summarize_dataset,
)
from medmcp_cohort.tools.review import confirm_selection, review_selection
from tests.dataset_fixtures import write_nifti

_SIDECAR: dict[str, object] = {"SeriesDescription": "t1_mprage", "MagneticFieldStrength": 3}

#: A file of the user's for every name pattern the tools tidy up by.
_USER_FILES: dict[str, str] = {
    "key_values_mine.csv": "subject,weight\n1,70\n",
    "json_table_mine.csv": "subject,score\n1,3\n",
    "groups_by_site.csv": "site,n\nA,4\n",
    "pixel_hints.csv": "my,own,hints\n",
    "notes_criteria.json": '{"my": "criteria"}\n',
    "notes_series.csv": "my,series\n",
    "notes_review_DRAFT.json": '{"my": "draft"}\n',
    "notes_review.json": '{"my": "review"}\n',
    "notes_confirmed.json": '{"my": "confirmation"}\n',
    "notes_confirmed.csv": "my,confirmation\n",
    ".write_test": "keep me\n",
}


def _bids(root: Path, subjects: tuple[str, ...] = ("01", "02")) -> Path:
    for subject in subjects:
        write_nifti(
            root / f"sub-{subject}" / "anat" / f"sub-{subject}_T1w.nii.gz", sidecar=_SIDECAR
        )
    return root


def _add_subject(root: Path) -> None:
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz", sidecar=_SIDECAR)


def _place(folder: Path, files: dict[str, str]) -> dict[Path, bytes]:
    placed: dict[Path, bytes] = {}
    for name, text in files.items():
        path = folder / name
        path.write_text(text, encoding="utf-8")
        placed[path] = path.read_bytes()
    return placed


def _assert_untouched(placed: dict[Path, bytes]) -> None:
    for path, data in placed.items():
        assert path.is_file(), f"{path.name} was moved or deleted"
        assert path.read_bytes() == data, f"{path.name} was changed"


def _archived(folder: Path) -> set[str]:
    return {p.name for p in (folder / ARCHIVE_DIRNAME).rglob("*") if p.is_file()}


def _text(result: Any) -> str:
    return json.dumps(result, default=str)


def _confirmed(root: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> dict[str, Any]:
    selected = select_series(root, {"sequence": ["T1"]}, name=name)
    reviewed = review_selection(Path(selected["selection_path"]), ["T1"])
    monkeypatch.setattr("medmcp_cohort.engine.review.MIN_REVIEW_AGE_S", 0.0)
    confirmed = confirm_selection(Path(reviewed["review_csv_path"]), user_reply="yes, go ahead")
    return {**selected, **reviewed, **confirmed}


def test_a_changed_index_archives_its_own_files_and_leaves_yours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-indexing a changed folder: the stack's results move, files of yours stay."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summarize_dataset(root, group_by="study_description")
    _confirmed(root, monkeypatch, "tof")
    index_dir = root / ".medmcp"
    placed = _place(index_dir, {**_USER_FILES, "tof_review.csv": "my,old,review\n"})
    _add_subject(root)

    result = index_dataset(root)

    _assert_untouched(placed)
    archived = _archived(index_dir)
    assert {
        "series_index.csv",
        "dataset_summary.json",
        "sessions.csv",
        "groups_by_study_description.csv",
        "tof_series.csv",
        "tof_criteria.json",
        "tof_review_DRAFT.csv",
        "tof_confirmed.json",
    } <= archived
    assert not archived & {p.name for p in placed}
    [summary] = (index_dir / ARCHIVE_DIRNAME).rglob("dataset_summary.json")
    assert json.loads(summary.read_text(encoding="utf-8"))["stale"] is True
    said = _text(result)
    assert "left in place" in said and "groups_by_site.csv" in said


def test_an_unchanged_index_deletes_none_of_your_side_files(tmp_path: Path) -> None:
    """Same rows again: side files, problems and tables lists of yours are not deleted."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    index_dir = root / ".medmcp"
    placed = _place(
        index_dir,
        {
            "key_values_mine.csv": "subject,weight\n1,70\n",
            "json_table_mine.csv": "subject,score\n1,3\n",
            "index_problems.csv": "my,problems\n",
            "tables.csv": "my,tables\n",
        },
    )

    index_dataset(root)

    _assert_untouched(placed)


#: Every tool that rebuilds a stale index before it answers.
_REBUILDING_CALLS: dict[str, Callable[[Path], object]] = {
    "summarize_dataset": lambda root: summarize_dataset(root),
    "query_index": lambda root: query_index(root, group_by=["sequence"]),
    "check_dataset": lambda root: check_dataset(root),
    "select_series": lambda root: select_series(root, {"sequence": ["T1"]}, name="other"),
    "identify_body_regions": lambda root: identify_body_regions(root),
    "pixel_second_opinion": lambda root: pixel_second_opinion(root),
}


@pytest.mark.parametrize("tool", list(_REBUILDING_CALLS))
def test_a_rebuild_inside_a_query_tool_leaves_your_files(tmp_path: Path, tool: str) -> None:
    """Every tool that rebuilds a stale index on the way archives only the stack's files."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summarize_dataset(root)
    select_series(root, {"sequence": ["T1"]}, name="tof")
    index_dir = root / ".medmcp"
    placed = _place(index_dir, _USER_FILES)
    _add_subject(root)

    with contextlib.suppress(ImportError):  # the image model is an optional extra
        _REBUILDING_CALLS[tool](root)  # ... and the stale index is rebuilt before it is needed

    _assert_untouched(placed)
    assert {"sessions.csv", "tof_series.csv", "tof_criteria.json"} <= _archived(index_dir)


def test_a_stale_index_too_large_to_rebuild_leaves_your_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Archive-and-refuse: the stack's old results move away, files of yours stay."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summarize_dataset(root)
    index_dir = root / ".medmcp"
    placed = _place(index_dir, _USER_FILES)
    _add_subject(root)
    monkeypatch.setenv(AUTO_REINDEX_ENV, "1")

    with pytest.raises(StaleIndexError) as raised:
        summarize_dataset(root)

    _assert_untouched(placed)
    assert {"series_index.csv", "dataset_summary.json", "sessions.csv"} <= _archived(index_dir)
    assert "left in place" in str(raised.value)


def test_a_selection_written_again_leaves_your_files_of_that_name(tmp_path: Path) -> None:
    """select_series under a taken name archives its earlier files, not yours."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    select_series(root, {"sequence": ["T1"]}, name="tof")
    index_dir = root / ".medmcp"
    placed = _place(
        index_dir,
        {"tof_review.json": '{"my": "review"}\n', "tof_review_DRAFT.html": "<p>mine</p>\n"},
    )

    result = select_series(root, {"sequence": ["T1"]}, name="tof")

    _assert_untouched(placed)
    assert {"tof_series.csv", "tof_criteria.json"} <= _archived(index_dir)
    assert "left in place" in _text(result)


def test_a_selection_name_taken_by_a_file_of_yours_is_refused(tmp_path: Path) -> None:
    """A file of yours where select_series would write is neither moved nor overwritten."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    index_dir = root / ".medmcp"
    placed = _place(index_dir, {"mine_series.csv": "my,own,list\n"})

    with pytest.raises(FileExistsError, match=r"mine_series\.csv"):
        select_series(root, {"sequence": ["T1"]}, name="mine")

    _assert_untouched(placed)
    assert not (index_dir / "mine_criteria.json").exists()


def test_review_and_confirm_again_leave_your_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second review and confirmation archive the earlier ones, never your files."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    first = _confirmed(root, monkeypatch, "tof")
    index_dir = root / ".medmcp"
    placed = _place(index_dir, {"tof_review.csv": "my,old,review\n"})

    reviewed = review_selection(Path(first["selection_path"]), ["T1"])
    _assert_untouched(placed)
    assert {"tof_review_DRAFT.csv", "tof_confirmed.csv", "tof_confirmed.json"} <= _archived(
        index_dir
    )
    assert "left in place" in _text(reviewed)

    confirm_selection(Path(reviewed["review_csv_path"]), user_reply="yes, go ahead")
    again = confirm_selection(Path(reviewed["review_csv_path"]), user_reply="yes, go ahead")
    _assert_untouched(placed)
    assert "moved to" in _text(again)
    archived = [p.name for p in (index_dir / ARCHIVE_DIRNAME).rglob("tof_confirmed.csv")]
    assert len(archived) == 2

    other = select_series(root, {"sequence": ["T1"]}, name="mine")
    review = review_selection(Path(other["selection_path"]), ["T1"])
    placed |= _place(index_dir, {"mine_confirmed.csv": "my,own,confirmation\n"})
    with pytest.raises(FileExistsError, match=r"mine_confirmed\.csv"):
        confirm_selection(Path(review["review_csv_path"]), user_reply="yes, go ahead")
    _assert_untouched(placed)
    assert not (index_dir / "mine_confirmed.json").exists()


def test_a_result_you_changed_counts_as_yours(tmp_path: Path) -> None:
    """A result of the stack's that was edited afterwards stays in place as it is now."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summarize_dataset(root)
    sessions = root / ".medmcp" / "sessions.csv"
    with sessions.open("a", encoding="utf-8") as handle:
        handle.write("my,note\n")
    placed = {sessions: sessions.read_bytes()}
    _add_subject(root)

    result = index_dataset(root)

    _assert_untouched(placed)
    assert "availability.csv" in _archived(root / ".medmcp")
    assert "sessions.csv" in _text(result)


def test_a_changed_result_about_to_be_written_again_is_moved_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review edited by hand and then made again: the edits move aside unchanged."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    first = _confirmed(root, monkeypatch, "tof")
    draft = Path(first["review_csv_path"])
    edited = draft.read_bytes() + b"my,note\n"
    draft.write_bytes(edited)

    result = review_selection(Path(first["selection_path"]), ["T1"])

    [kept] = (draft.parent / ARCHIVE_DIRNAME).rglob(draft.name)
    assert kept.read_bytes() == edited
    assert draft.read_bytes() != edited
    assert "moved as it is" in _text(result)
