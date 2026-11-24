"""Stale indexes are rebuilt or archived, and old results never sit next to new ones.

Rehearsal R3 / U5 against the core: summarize_dataset refused a schema-6 index,
and the model read the old ``.medmcp/dataset_summary.json`` and an old
``<name>_confirmed.csv`` from an earlier run instead, reporting them as current.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from medmcp_cohort.engine.dataset_query import StaleIndexError
from medmcp_cohort.engine.index_freshness import engine_id
from medmcp_cohort.engine.index_upkeep import (
    ARCHIVE_DIRNAME,
    ARCHIVE_README,
    AUTO_REINDEX_ENV,
    auto_reindex_limit,
    mark_summary_stale,
)
from medmcp_cohort.engine.written import record_written
from medmcp_cohort.tools.dataset import (
    check_dataset,
    index_dataset,
    query_index,
    select_series,
    summarize_dataset,
)
from medmcp_cohort.tools.review import confirm_selection, review_selection
from tests import core_contract
from tests.dataset_fixtures import write_nifti

_SIDECAR: dict[str, object] = {"SeriesDescription": "t1_mprage", "MagneticFieldStrength": 3}


def _bids(root: Path, subjects: tuple[str, ...] = ("01", "02")) -> Path:
    for subject in subjects:
        write_nifti(
            root / f"sub-{subject}" / "anat" / f"sub-{subject}_T1w.nii.gz", sidecar=_SIDECAR
        )
    return root


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_schema_6(index_dir: Path) -> None:
    """Make the index look like one an older stack wrote (schema 6, no engine hash)."""
    path = index_dir / "dataset_summary.json"
    summary = _read(path)
    summary["schema_version"] = 6
    del summary["engine"]
    summary["n_subjects"] = 3774  # what the old summary claimed
    path.write_text(json.dumps(summary), encoding="utf-8")
    record_written(path)  # as the stack wrote it


def _archives(folder: Path) -> list[Path]:
    return sorted(p for p in (folder / ARCHIVE_DIRNAME).glob("*") if p.is_dir())


def _confirmed_selection(root: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> dict[str, Any]:
    selected = select_series(root, {"sequence": ["T1"]}, name=name)
    reviewed = review_selection(Path(selected["selection_path"]), ["T1"])
    monkeypatch.setattr("medmcp_cohort.engine.review.MIN_REVIEW_AGE_S", 0.0)
    confirmed = confirm_selection(Path(reviewed["review_csv_path"]), user_reply="yes, go ahead")
    return {**selected, **reviewed, **confirmed}


def test_budget_defaults_and_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """20,000 files by default; the environment can lower it or turn it off."""
    monkeypatch.delenv(AUTO_REINDEX_ENV, raising=False)
    assert auto_reindex_limit() == 20_000
    monkeypatch.setenv(AUTO_REINDEX_ENV, "0")
    assert auto_reindex_limit() == 0
    monkeypatch.setenv(AUTO_REINDEX_ENV, "not a number")
    assert auto_reindex_limit() == 20_000


def test_r3_schema_6_index_is_rebuilt_and_the_old_summary_archived(tmp_path: Path) -> None:
    """R3: the summary answers from a rebuilt index; the old one is out of reach and marked."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summarize_dataset(root)  # leaves sessions.csv etc. from the old index
    index_dir = root / ".medmcp"
    _as_schema_6(index_dir)
    (index_dir / "sessions.csv").write_text("subject_id\nghost\n", encoding="utf-8")

    result = summarize_dataset(root)

    assert result["n_subjects"] == 2
    notice = result.get("notice") or ""
    assert "index schema 6" in notice and "rebuilt" in notice
    assert result["_render"].startswith("SAY THIS FIRST")
    current = _read(index_dir / "dataset_summary.json")
    assert current["engine"] == engine_id() and current["n_subjects"] == 2
    assert "stale" not in current
    # No file in the index folder still holds the old figures ...
    assert "ghost" not in (index_dir / "sessions.csv").read_text(encoding="utf-8")


def test_rebuild_with_changed_rows_archives_the_old_index_and_its_results(
    tmp_path: Path,
) -> None:
    """A stale index whose rows change: the old index and derived files go to the archive."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summarize_dataset(root)
    check_dataset(root)
    index_dir = root / ".medmcp"
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz", sidecar=_SIDECAR)

    result = query_index(root, group_by=["sequence"])

    assert result["n_subjects"] == 3
    assert "held 4 files when it was indexed and holds 6" in (result.get("notice") or "")
    [archive] = _archives(index_dir)
    assert archive.name.endswith("_stale-index")
    moved = {p.name for p in archive.iterdir()}
    assert {"series_index.csv", "dataset_summary.json", "sessions.csv", "discrepancies.csv"} <= (
        moved
    )
    assert str(archive) in (result.get("notice") or "")
    old = _read(archive / "dataset_summary.json")
    assert old["stale"] is True
    assert old["note"].startswith("OUT OF DATE")
    assert old["description"].startswith("OUT OF DATE")
    assert list(old)[:2] == ["stale", "note"]
    quoted = core_contract.summary_description(archive / "dataset_summary.json")
    assert quoted is not None and quoted.startswith("OUT OF DATE")
    assert "OUT OF DATE" in (archive / ARCHIVE_README).read_text(encoding="utf-8")
    assert not (index_dir / "sessions.csv").exists()
    assert not (index_dir / "discrepancies.csv").exists()


def test_above_the_budget_the_stale_index_is_archived_and_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Too large to rebuild: refuse with the exact call and leave nothing stale behind."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summarize_dataset(root)
    index_dir = root / ".medmcp"
    _confirmed_selection(root, monkeypatch, "tof_angio")
    _as_schema_6(index_dir)
    monkeypatch.setenv(AUTO_REINDEX_ENV, "1")

    with pytest.raises(StaleIndexError) as raised:
        summarize_dataset(root)

    message = str(raised.value)
    assert f"index_dataset(dataset_dir='{root}')" in message
    assert "holds 4 files, more than the 1 rebuilt automatically" in message
    [archive] = _archives(index_dir)
    assert str(archive) in message
    left = {p.name for p in index_dir.iterdir() if p.is_file()}
    assert left == set(), left  # no index, summary, selection or confirmation to misread
    moved = {p.name for p in archive.iterdir()}
    assert {"dataset_summary.json", "tof_angio_confirmed.csv", "tof_angio_criteria.json"} <= moved
    assert _read(archive / "dataset_summary.json")["stale"] is True
    with pytest.raises(core_contract.ConfirmationError, match="not a confirmation record"):
        core_contract.check_confirmation(
            archive / "tof_angio_confirmed.csv",
            (archive / "tof_angio_confirmed.csv").read_bytes(),
        )
    # Asking again says there is no index (instead of answering from old files).
    with pytest.raises(FileNotFoundError, match="index_dataset"):
        summarize_dataset(root)
    index_dataset(root)
    assert summarize_dataset(root)["n_subjects"] == 2


def test_u5_confirmed_selection_from_an_older_index_is_archived_on_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U5: an old confirmation made against another index never sits next to the new one."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    index_dir = root / ".medmcp"
    old = _confirmed_selection(root, monkeypatch, "tof_angio")
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz", sidecar=_SIDECAR)

    result = select_series(root, {"sequence": ["T1"]}, name="other")

    assert result["n_selected_subjects"] == 3
    assert "tof_angio" in (result.get("notice") or "") or "selections" in (
        result.get("notice") or ""
    )
    for key in ("confirmed_path", "provenance_path", "review_csv_path", "selection_path"):
        assert not Path(old[key]).exists(), key
    archived = [p for a in _archives(index_dir) for p in a.iterdir()]
    names = {p.name for p in archived}
    assert {"tof_angio_confirmed.csv", "tof_angio_confirmed.json", "tof_angio_series.csv"} <= names
    record = _read(next(p for p in archived if p.name == "tof_angio_confirmed.json"))
    assert record["stale"] is True
    assert core_contract.CONFIRMATION_MARKER not in record


def test_explicit_reindex_archives_selections_of_the_old_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """index_dataset on a changed folder moves selections made against the old rows."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    old = _confirmed_selection(root, monkeypatch, "sel")
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz", sidecar=_SIDECAR)

    result = index_dataset(root)

    assert "moved out of the way" in (result.get("notice") or "")
    assert not Path(old["confirmed_path"]).exists()


def test_unchanged_reindex_keeps_selections_and_derived_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Indexing an unchanged folder again (every new chat does) archives nothing."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summarize_dataset(root)
    old = _confirmed_selection(root, monkeypatch, "sel")

    result = index_dataset(root)

    assert "notice" not in result
    assert Path(old["confirmed_path"]).is_file()
    assert (root / ".medmcp" / "sessions.csv").is_file()
    assert not (root / ".medmcp" / ARCHIVE_DIRNAME).exists()


def test_rebuild_with_identical_rows_keeps_a_valid_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rules changed but the rows did not: the selection still matches and is reviewed."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    selected = select_series(root, {"sequence": ["T1"]}, name="sel")
    summary_path = root / ".medmcp" / "dataset_summary.json"
    summary = _read(summary_path)
    summary["engine"] = "0000000000000000"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    reviewed = review_selection(Path(selected["selection_path"]), ["T1"])

    assert "was rebuilt" in (reviewed.get("notice") or "")
    kept = "still match the rebuilt index and were kept: 'sel' (selected"
    assert kept in (reviewed.get("notice") or "")
    assert reviewed["counts"]["ok"] == 2


def test_a_copied_dataset_rebuilds_its_own_folder(tmp_path: Path) -> None:
    """<dataset>/.medmcp is rebuilt from <dataset>, not from the recorded old place."""
    import shutil

    first = _bids(tmp_path / "first")
    index_dataset(first)
    copy = tmp_path / "copy"
    shutil.copytree(first, copy)
    _bids(copy, ("01", "02", "03"))
    _as_schema_6(copy / ".medmcp")

    result = summarize_dataset(copy)

    assert result["n_subjects"] == 3
    assert _read(copy / ".medmcp" / "dataset_summary.json")["dataset_dir"] == str(copy)
    assert _read(first / ".medmcp" / "dataset_summary.json")["n_subjects"] == 2


def test_review_of_a_selection_from_a_stale_index_is_refused_and_archived(
    tmp_path: Path,
) -> None:
    """The index is rebuilt, the rows differ: the selection is archived, select again."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    selected = select_series(root, {"sequence": ["T1"]}, name="tof")
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz", sidecar=_SIDECAR)

    with pytest.raises(ValueError, match=r"select_series\(index_path=.*name='tof'\)") as raised:
        review_selection(Path(selected["selection_path"]), ["T1"])

    assert "rebuilt" in str(raised.value)
    assert not Path(selected["selection_path"]).exists()
    assert summarize_dataset(root)["n_subjects"] == 3


def test_reusing_a_selection_name_archives_the_earlier_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """select_series with an existing name moves the earlier selection, review and confirmation."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    old = _confirmed_selection(root, monkeypatch, "tof_angio")

    again = select_series(root, {"sequence": ["T1"], "subjects": ["01"]}, name="tof_angio")

    notice = again.get("notice") or ""
    assert "earlier selection 'tof_angio'" in notice
    assert again["_render"].startswith("SAY THIS FIRST")
    assert Path(again["selection_path"]).is_file()
    assert not Path(old["confirmed_path"]).exists()
    assert not Path(old["review_csv_path"]).exists()
    [archive] = _archives(root / ".medmcp")
    assert archive.name.endswith("_replaced-tof_angio")
    assert str(archive) in notice
    assert {p.name for p in archive.iterdir()} >= {
        "tof_angio_series.csv",
        "tof_angio_criteria.json",
        "tof_angio_review_DRAFT.csv",
        "tof_angio_confirmed.csv",
        ARCHIVE_README,
    }
    with pytest.raises(core_contract.ConfirmationError):
        core_contract.check_confirmation(
            archive / "tof_angio_confirmed.csv",
            (archive / "tof_angio_confirmed.csv").read_bytes(),
        )


def test_reviewing_again_archives_the_earlier_review_and_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second review of the same manifest moves the earlier review and its confirmation."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    old = _confirmed_selection(root, monkeypatch, "sel")

    again = review_selection(Path(old["selection_path"]), ["T1"])

    assert "earlier review of selection 'sel'" in (again.get("notice") or "")
    assert Path(again["review_csv_path"]).is_file()
    assert Path(old["selection_path"]).is_file()  # the manifest itself stays
    assert not Path(old["confirmed_path"]).exists()


def test_confirming_again_archives_the_earlier_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second confirmation of the same review moves the earlier one and says so."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    old = _confirmed_selection(root, monkeypatch, "sel")

    again = confirm_selection(
        Path(old["review_csv_path"]),
        user_reply="exclude 02 please",
        overrides=[{"subject_id": "sub-02", "role": "T1", "series": "exclude"}],
    )

    assert "earlier confirmation of selection 'sel'" in (again.get("notice") or "")
    assert again["n_subject_sessions_excluded"] == 1
    summary = core_contract.check_confirmation(
        Path(again["confirmed_path"]), Path(again["confirmed_path"]).read_bytes()
    )
    assert summary["excluded"] == 1


def test_confirming_a_review_of_an_older_index_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review made before the index changed cannot be confirmed."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    selected = select_series(root, {"sequence": ["T1"]}, name="sel")
    reviewed = review_selection(Path(selected["selection_path"]), ["T1"])
    monkeypatch.setattr("medmcp_cohort.engine.review.MIN_REVIEW_AGE_S", 0.0)
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz", sidecar=_SIDECAR)
    index_dataset(root)  # archives the selection made against the old rows

    with pytest.raises((ValueError, FileNotFoundError)):
        confirm_selection(Path(reviewed["review_csv_path"]), user_reply="yes, go ahead")
    assert not list((root / ".medmcp").glob("sel_confirmed.*"))


def test_mark_summary_stale_is_idempotent(tmp_path: Path) -> None:
    """Marking twice keeps one note and one prefix."""
    path = tmp_path / "dataset_summary.json"
    path.write_text(json.dumps({"description": "2 subjects", "n_subjects": 2}), encoding="utf-8")
    mark_summary_stale(path, "schema 6", "call summarize_dataset")
    mark_summary_stale(path, "schema 6", "call summarize_dataset")
    marked = _read(path)
    assert marked["stale"] is True
    assert marked["description"] == "OUT OF DATE: 2 subjects"
    assert marked["n_subjects"] == 2
