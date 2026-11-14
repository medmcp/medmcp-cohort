"""Alternatives in ``require_in_session`` and ``require`` ("T2 or STIR")."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from medmcp_cohort.engine.dataset_query import parse_requirement_group
from medmcp_cohort.tools.dataset import index_dataset, select_series, summarize_dataset
from tests.dataset_fixtures import write_series

# --------------------------------------------------------------------------- #
# Alternatives in requirements ("T2 or STIR")
# --------------------------------------------------------------------------- #


def _sarcoma_tree(root: Path) -> Path:
    write_series(root / "a" / "t1", patient="STS_1", study_date="20000903", description="AXT1")
    write_series(
        root / "a" / "t2", patient="STS_1", study_date="20000903", description="T2 FAT SAT"
    )
    write_series(root / "b" / "t1", patient="STS_2", study_date="20000904", description="AX T1")
    write_series(
        root / "b" / "stir",
        patient="STS_2",
        study_date="20000904",
        description="T2ST LT",
        ScanningSequence="IR",
    )
    write_series(root / "c" / "t1", patient="STS_3", study_date="20000905", description="T1 SE")
    return root


@pytest.mark.parametrize(
    "requirement",
    [[["T2", "STIR"], "T1"], ["T2|STIR", "T1"], ["T2 or STIR", "T1"]],
)
def test_require_in_session_accepts_alternatives(
    tmp_path: Path, requirement: list[str | list[str]]
) -> None:
    """``[["T2", "STIR"], "T1"]`` keeps sessions with T1 and either T2 or STIR."""
    root = _sarcoma_tree(tmp_path / "sts")
    index_dataset(root, tmp_path / "work")
    result = select_series(tmp_path / "work", {"require_in_session": requirement})
    assert result["selected_subjects"] == ["STS_1", "STS_2"]
    assert result["flow"][-1]["criterion"] == "session holds all of (T2 or STIR), T1"
    criteria = json.loads(Path(result["criteria_path"]).read_text())["criteria"]
    assert criteria["require_in_session"] == [["T2", "STIR"], "T1"]

    plain = select_series(tmp_path / "work", {"require_in_session": ["T2", "T1"]})
    assert plain["selected_subjects"] == ["STS_1"]


def test_summarize_requirements_accept_alternatives(tmp_path: Path) -> None:
    """``summarize_dataset(require=...)`` counts an alternative as one requirement."""
    root = _sarcoma_tree(tmp_path / "sts")
    index_dataset(root, tmp_path / "work")
    summary = summarize_dataset(tmp_path / "work", require=[["T2", "STIR"], "T1"])
    assert summary["required"] == ["T2 or STIR", "T1"]
    assert summary["sessions_with_each_required"] == {"T2 or STIR": 2, "T1": 3}
    assert summary["n_sessions_with_all_required"] == 2


def test_requirement_groups_parse_and_fail_clearly() -> None:
    """Alternatives keep the contrast notation; empty or unknown ones are errors."""
    assert parse_requirement_group(["T1+contrast", "FLAIR"]) == [("T1", "yes"), ("FLAIR", None)]
    assert parse_requirement_group("T2 | STIR") == [("T2", None), ("STIR", None)]
    with pytest.raises(ValueError, match="empty requirement"):
        parse_requirement_group([])
    with pytest.raises(ValueError, match="Valid sequences"):
        parse_requirement_group(["T2", "T9"])
