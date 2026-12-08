"""A stale index is refused, not silently summarised (rehearsal D2: 3,774 subjects for 91)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import cast

import pytest

from medmcp_cohort.engine.dataset_index import INDEX_SCHEMA_VERSION, SUMMARY_FILENAME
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


def test_file_rewritten_with_an_older_time_makes_the_index_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same count, no newer time (cp -p, a restore from backup): the digest sees it."""
    monkeypatch.setenv("MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES", "0")
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    target = root / "sub-01" / "anat" / "sub-01_T1w.nii.gz"
    folder_times = target.parent.stat()
    earlier = target.stat().st_mtime - 1000
    target.write_bytes(target.read_bytes() + b"\0")
    os.utime(target, (earlier, earlier))
    os.utime(target.parent, ns=(folder_times.st_atime_ns, folder_times.st_mtime_ns))
    with pytest.raises(StaleIndexError, match="renamed, resized or rewritten"):
        load_index(root)


def test_fingerprint_of_an_older_version_is_compared_on_its_old_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A v1 index (no digest) of an unchanged folder stays current; a changed one is stale."""
    monkeypatch.setenv("MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES", "0")
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summary_path = root / ".medmcp" / "dataset_summary.json"
    summary = _summary(root / ".medmcp")
    fingerprint = cast("dict[str, object]", summary["fingerprint"])
    summary["fingerprint"] = {
        key: value for key, value in fingerprint.items() if key not in ("version", "digest")
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    current = summarize_dataset(root)
    assert current["n_subjects"] == 2
    assert not current.get("notice")
    assert "digest" not in cast("dict[str, object]", _summary(root / ".medmcp")["fingerprint"])
    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz")
    with pytest.raises(StaleIndexError, match="held 2 files when it was indexed and holds 3"):
        summarize_dataset(root)


def test_fingerprint_of_v030_is_compared_on_its_name_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A v0.3.0 index (a name hash, no digest) still sees a renamed file."""
    monkeypatch.setenv("MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES", "0")
    root = _bids(tmp_path / "bids")
    index_dataset(root)
    summary_path = root / ".medmcp" / "dataset_summary.json"
    summary = _summary(root / ".medmcp")
    fingerprint = cast("dict[str, object]", summary["fingerprint"])
    summary["fingerprint"] = {
        key: value for key, value in fingerprint.items() if key not in ("version", "digest")
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert not summarize_dataset(root).get("notice")
    scan = next((root / "sub-01" / "anat").glob("*.nii.gz"))
    scan.rename(scan.with_name("sub-01_run-2_T1w.nii.gz"))
    with pytest.raises(StaleIndexError, match="renamed or moved"):
        summarize_dataset(root)


def test_folder_too_large_to_check_is_said_not_taken_as_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the walk runs out of time the tools say the index was not checked."""
    from medmcp_cohort.engine import index_freshness

    root = _bids(tmp_path / "bids")
    index_dataset(root)
    monkeypatch.setattr(index_freshness, "FINGERPRINT_BUDGET_S", -1.0)
    monkeypatch.setattr(index_freshness, "_NOT_CHECKED_RECENTLY", {})
    status = index_freshness.index_status(
        root / ".medmcp" / "series_index.csv", SUMMARY_FILENAME, INDEX_SCHEMA_VERSION
    )
    assert status.state == index_freshness.NOT_CHECKED
    summary = summarize_dataset(root)
    notice = summary.get("notice") or ""
    assert "not checked against its folder" in notice
    assert "too large to check" in notice
    assert "index_dataset(dataset_dir=" in notice
    assert summary["_render"].startswith("SAY THIS FIRST")
    selected = select_series(root, {"sequence": ["T1"]})
    assert "not checked" in (selected.get("notice") or "")


def test_manifests_from_an_out_of_date_index_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Table and batch tools refuse a selection made from a stale or rewritten index."""
    from medmcp_cohort.tools.batch import plan_batch
    from medmcp_cohort.tools.ingest import ingest_table
    from medmcp_cohort.tools.transform import transform_table

    monkeypatch.setenv("MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES", "0")
    root = _bids(tmp_path / "bids")
    work = tmp_path / "work"
    index_dataset(root)
    manifest = Path(select_series(root, {"sequence": ["T1"]})["selection_path"])
    assert transform_table([str(manifest)], output_path=work / "ok.csv")["rows"] == 2

    index_csv = root / ".medmcp" / "series_index.csv"
    original = index_csv.read_bytes()
    index_csv.write_bytes(original + b"\n")  # the index was rewritten since the selection
    with pytest.raises(StaleIndexError, match="earlier version of the index"):
        transform_table([str(manifest)], output_path=work / "t.csv")
    index_csv.write_bytes(original)

    write_nifti(root / "sub-03" / "anat" / "sub-03_T1w.nii.gz")
    with pytest.raises(StaleIndexError, match="which is stale: the folder held 2 files"):
        ingest_table(manifest, output_dir=work)
    with pytest.raises(StaleIndexError, match="plan_batch: the selection"):
        plan_batch(manifest, root, {"t1": "*T1w*"}, output_dir=work)


def test_confirmed_manifest_from_a_gone_index_is_refused(tmp_path: Path) -> None:
    """A confirmed list names its index in <name>_confirmed.json; a missing one refuses."""
    from medmcp_cohort.engine.index_upkeep import check_manifest_index

    confirmed = tmp_path / "pick_confirmed.csv"
    confirmed.write_text("subject_id,session_id,path,role\n", encoding="utf-8")
    record = {"index": {"path": str(tmp_path / "gone" / "series_index.csv"), "sha256": "x"}}
    (tmp_path / "pick_confirmed.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(StaleIndexError, match=r"confirmed selection .* no longer there"):
        check_manifest_index([confirmed], what="plan_batch")
    assert check_manifest_index([tmp_path / "other.csv", None], what="plan_batch") == ""


def test_ingest_table_reads_a_select_series_manifest(tmp_path: Path) -> None:
    """A manifest has its own subject_id column, one row per series: it ingests."""
    from medmcp_cohort.tools.ingest import ingest_table

    root = _bids(tmp_path / "bids")
    index_dataset(root)
    manifest = Path(select_series(root, {"sequence": ["T1"]})["selection_path"])
    cohort = ingest_table(manifest, output_dir=tmp_path / "work")
    assert cohort["n_subjects"] == 2
    from medmcp_cohort.engine.anndata_io import load_anndata

    adata = load_anndata(cohort["anndata_path"])
    assert sorted(adata.obs["subject_id"].astype(str)) == ["sub-01", "sub-02"]
