"""A stale index is refused, not silently summarised (rehearsal D2: 3,774 subjects for 91)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from medmcp_cohort.engine.dataset_query import StaleIndexError, load_index
from medmcp_cohort.engine.index_freshness import engine_id, folder_fingerprint
from medmcp_cohort.engine.written import record_written
from medmcp_cohort.tools.dataset import (
    check_dataset,
    index_dataset,
    select_series,
    summarize_dataset,
)
from tests.dataset_fixtures import write_nifti


def _bids(root: Path) -> Path:
    for subject in ("01", "02"):
        write_nifti(root / f"sub-{subject}" / "anat" / f"sub-{subject}_T1w.nii.gz")
    return root


def _summary(index_dir: Path) -> dict[str, object]:
    return json.loads((index_dir / "dataset_summary.json").read_text(encoding="utf-8"))


def test_fresh_index_loads_and_records_engine_and_fingerprint(tmp_path: Path) -> None:
    """A fresh index carries the engine hash and the folder fingerprint and loads."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summary = _summary(root / ".medmcp")
    assert summary["engine"] == engine_id()
    assert summary["fingerprint"] == folder_fingerprint(root)
    assert len(load_index(root)) == 2
    assert summarize_dataset(root)["n_subjects"] == 2


def test_index_from_older_rules_is_refused_by_every_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Above the rebuild budget an index from other rules is refused with the re-index call."""
    monkeypatch.setenv("MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES", "0")
    root = _bids(tmp_path / "bids")
    for call in (
        lambda: summarize_dataset(root),
        lambda: select_series(root, {"sequence": ["T1"]}, output_dir=tmp_path / "w"),
        lambda: check_dataset(root, output_dir=tmp_path / "w"),
    ):
        index_dataset(root)
        summary_path = root / ".medmcp" / "dataset_summary.json"
        summary = _summary(root / ".medmcp")
        summary["engine"] = "0000000000000000"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        record_written(summary_path)  # as a stack with other rules wrote it
        with pytest.raises(StaleIndexError, match=r"stale.*index_dataset\(dataset_dir="):
            call()
        # The refused index is archived: nothing stale is left to read.
        assert not summary_path.exists()
    index_dataset(root)  # re-indexing clears it
    assert summarize_dataset(root)["n_subjects"] == 2


def test_index_from_older_rules_is_rebuilt_within_the_budget(tmp_path: Path) -> None:
    """Below the budget the query tools rebuild an index from other rules and say so."""
    root = _bids(tmp_path / "bids")
    summary_path = root / ".medmcp" / "dataset_summary.json"
    for call in (
        lambda: summarize_dataset(root),
        lambda: select_series(root, {"sequence": ["T1"]}, output_dir=tmp_path / "w"),
        lambda: check_dataset(root, output_dir=tmp_path / "w"),
    ):
        index_dataset(root)
        summary = _summary(root / ".medmcp")
        summary["engine"] = "0000000000000000"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        result = call()
        assert "out of date" in (result.get("notice") or "")
        assert "was rebuilt" in result["_render"].split("\n")[0]
        assert _summary(root / ".medmcp")["engine"] == engine_id()


def test_older_schema_and_missing_engine_are_stale(tmp_path: Path) -> None:
    """Schema 6 indexes (before the engine hash) are refused."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summary_path = root / ".medmcp" / "dataset_summary.json"
    summary = _summary(root / ".medmcp")
    summary["schema_version"] = 6
    del summary["engine"]
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(StaleIndexError, match="schema 6"):
        load_index(root)


def test_added_or_changed_files_make_the_index_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file added after indexing, or rewritten, makes the index stale."""
    monkeypatch.setenv("MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES", "0")
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz")
    with pytest.raises(StaleIndexError, match="held 2 files when it was indexed and holds 3"):
        summarize_dataset(root)
    index_dataset(root)
    assert summarize_dataset(root)["n_subjects"] == 3
    target = root / "sub-01" / "anat" / "sub-01_T1w.nii.gz"
    later = target.stat().st_mtime + 100
    os.utime(target, (later, later))
    with pytest.raises(StaleIndexError, match="changed after it was indexed"):
        load_index(root)
    monkeypatch.delenv("MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES")
    rebuilt = summarize_dataset(root)
    assert rebuilt["n_subjects"] == 3
    assert "changed after it was indexed" in (rebuilt.get("notice") or "")


def test_outputs_in_dot_folders_and_the_index_folder_do_not_count(tmp_path: Path) -> None:
    """Tool outputs next to the index (also inside the dataset) keep it fresh."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    select_series(root, {"sequence": ["T1"]})  # writes into .medmcp
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("x", encoding="utf-8")
    assert summarize_dataset(root)["n_subjects"] == 2
    inside = root / "derivatives" / "medmcp"
    index_dataset(root, inside)
    select_series(inside, {"sequence": ["T1"]}, output_dir=inside)
    assert summarize_dataset(inside / "series_index.csv")["n_subjects"] == 2


def test_hand_made_index_without_summary_is_not_checked(tmp_path: Path) -> None:
    """A series_index.csv without dataset_summary.json (a test table) still loads."""
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    (root / ".medmcp" / "dataset_summary.json").unlink()
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz")
    assert len(load_index(root)) == 2
