"""Summaries that point at interval tables, count bare sequences right and name drop-outs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS
from medmcp_cohort.engine.table_inventory import is_plain_age
from medmcp_cohort.tools.dataset import (
    index_dataset,
    query_index,
    select_series,
    summarize_dataset,
)
from tests.dataset_fixtures import write_nifti
from tests.test_review import series


def _tbi(root: Path) -> Path:
    """ds000220-like: no sidecars, intervals in participants.tsv as whole months."""
    for subject, sessions in (("tbi01", 3), ("control01", 2)):
        for number in range(1, sessions + 1):
            write_nifti(
                root
                / f"sub-{subject}"
                / f"ses-{number}"
                / "anat"
                / (f"sub-{subject}_ses-{number}_T1w.nii.gz")
            )
    (root / "dataset_description.json").write_text('{"Name": "tbi", "BIDSVersion": "1.6"}')
    (root / "participants.tsv").write_text(
        "participant_id\tage\tsex\tmonths_injury_time1\tmonths_time1_time2\tmonths_time2_time3\n"
        "sub-tbi01\t23\tM\t2\t3\t6\nsub-control01\t30\tF\tn/a\t3\tn/a\n"
    )
    return root


def test_participants_months_columns_are_named_as_date_sources(tmp_path: Path) -> None:
    """D3: participants.tsv months_* columns appear in tables_that_may_hold_dates."""
    root = _tbi(tmp_path / "bids")
    index_dataset(root)
    result = summarize_dataset(root)
    assert result["intervals_available"] is False
    assert result["dates"]["tables_that_may_hold_dates"] == ["participants.tsv"]
    assert "months_time1_time2" in str(result["dates"]["note"])
    assert "age" not in str(result["dates"]["note"]).split("columns: ")[1].split(")")[0]


def test_participants_with_only_age_is_not_a_date_source(tmp_path: Path) -> None:
    """A participants.tsv with age and sex only is not offered for intervals."""
    root = tmp_path / "bids"
    write_nifti(root / "sub-01" / "anat" / "sub-01_T1w.nii.gz")
    (root / "dataset_description.json").write_text('{"Name": "x", "BIDSVersion": "1.6"}')
    (root / "participants.tsv").write_text("participant_id\tage\tsex\nsub-01\t40\tF\n")
    index_dataset(root)
    assert summarize_dataset(root)["dates"]["tables_that_may_hold_dates"] == []


def test_plain_age_vs_age_at_visit() -> None:
    """An age column says how old someone is; age_at_ses-2 says when a visit was."""
    assert is_plain_age("age")
    assert is_plain_age("Age (years)")
    assert not is_plain_age("age_at_scan")
    assert not is_plain_age("age_ses-2")


def _lumiere_like(index_dir: Path) -> Path:
    rows = []
    for session, have in (
        ("week-000", ("T1", "CT1", "T2", "FLAIR")),
        ("week-012", ("CT1", "T2", "FLAIR")),
    ):
        for name in have:
            rows.append(
                series(
                    "Patient-001",
                    session=session,
                    number=None,
                    description=name,
                    sequence="T1" if name in {"T1", "CT1"} else name,
                    contrast="yes" if name == "CT1" else "unknown",
                    input_kind="nifti",
                )
            )
    index_dir.mkdir(parents=True)
    path = index_dir / "series_index.csv"
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(path, index=False)
    return path


def test_bare_t1_next_to_t1_contrast_is_the_unenhanced_t1(tmp_path: Path) -> None:
    """D2 LUMIERE: 'T1' next to 'T1+contrast' must not be filled by the CT1."""
    index = _lumiere_like(tmp_path / "idx")
    result = summarize_dataset(index, require=["T1", "T1+contrast", "T2", "FLAIR"])
    assert result["sessions_with_each_required"] == {
        "T1-contrast": 1,
        "T1+contrast": 2,
        "T2": 2,
        "FLAIR": 2,
    }
    assert result["n_sessions_with_all_required"] == 1
    assert "read as T1-contrast" in str(result["requirement_note"])
    selected = select_series(
        index,
        {"sequence": ["T1"], "require_in_session": ["T1", "T1+contrast"]},
        output_dir=tmp_path / "w",
    )
    assert selected["n_selected_sessions"] == 1


def test_selection_names_the_subjects_each_step_removed(tmp_path: Path) -> None:
    """D7: the flow says who dropped out, not only how many."""
    rows = [
        series("STS_001", description="T1"),
        series("STS_009", description="T1", is_derived=True),
    ]
    index_dir = tmp_path / "idx"
    index_dir.mkdir()
    index = index_dir / "series_index.csv"
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(index, index=False)
    result = select_series(
        index, {"sequence": ["T1"], "exclude_derived": True}, output_dir=tmp_path / "w"
    )
    removed = [step["subjects_removed_ids"] for step in result["flow"]]
    assert ["STS_009"] in removed
    assert "subjects_removed_ids" in result["_render"]


def test_summary_of_a_multi_collection_folder_answers_per_collection(tmp_path: Path) -> None:
    """R1: the render lists every collection's counts and forbids totals alone."""
    root = tmp_path / "data"
    for patient in ("patient01", "patient02", "patient03"):
        write_nifti(root / "cross_sectional" / "raw" / patient / "FLAIR.nii.gz")
    for patient in ("patient01", "patient02"):
        for study in ("study1", "study2"):
            write_nifti(root / "longitudinal" / "raw" / patient / f"{study}_FLAIR.nii.gz")
    index_dataset(root)
    render = summarize_dataset(root)["_render"]
    assert "ANSWER PER COLLECTION" in render
    assert "cross_sectional/raw: 3 subjects, 3 sessions" in render
    assert (
        "ANSWER PER COLLECTION"
        not in summarize_dataset(root, collection="cross_sectional/raw")["_render"]
    )


def test_query_index_counts_by_description_and_group(tmp_path: Path) -> None:
    """D6-style counts without a script: series per study description, filtered by text."""
    rows = [
        series(
            "R01",
            session="s1",
            description="tumor seg",
            sequence="segmentation",
            study_description="Preop",
        ),
        series(
            "R01",
            session="s2",
            description="tumor_residual seg",
            sequence="segmentation",
            study_description="Intraop",
        ),
        series(
            "R02",
            session="s1",
            description="tumor seg",
            sequence="segmentation",
            study_description="Preop",
        ),
        series(
            "R02", session="s1", description="T1 post", contrast="yes", study_description="Preop"
        ),
    ]
    index_dir = tmp_path / "idx"
    index_dir.mkdir()
    index = index_dir / "series_index.csv"
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(index, index=False)
    result = query_index(index, where={"series_description": "seg"}, group_by=["study_description"])
    assert (result["n_series"], result["n_sessions"], result["n_subjects"]) == (3, 3, 2)
    groups = pd.read_csv(str(result["groups_path"]))
    assert groups.set_index("study_description")["n_subjects"].to_dict() == {
        "Preop": 2,
        "Intraop": 1,
    }
    exact = query_index(index, where={"series_description": "re:^tumor seg$", "subject_id": "r02"})
    assert exact["n_series"] == 1
    with pytest.raises(ValueError, match="unknown where field"):
        query_index(index, where={"no_such_field": "x"})
