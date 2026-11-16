"""The selection tools steer the next step and ask instead of deciding silently."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS
from medmcp_cohort.engine.dataset_query import load_index, query_index, select_from_index
from medmcp_cohort.tools.dataset import query_index as query_index_tool
from medmcp_cohort.tools.dataset import select_series
from medmcp_cohort.tools.notice import LEADING_KEYS
from medmcp_cohort.tools.review import confirm_selection, review_selection
from tests.test_review import series


def _index(folder: Path, rows: list[dict[str, object]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "series_index.csv"
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(path, index=False)
    return path


def _angio_rows() -> list[dict[str, object]]:
    rows = [
        series(f"P0{n}", description=f"TOF 3D multi-slab {n}", sequence="angio")
        for n in range(1, 6)
    ]
    # Labelled angio by the header, but its description lacks the text asked for.
    rows.append(series("P06", description="MRV 3D", sequence="angio"))
    return rows


def _t2_rows() -> list[dict[str, object]]:
    return [
        series("P01", description="T2 TSE", sequence="T2"),
        series("P02", description="T2 TSE", sequence="T2"),
        series("P03", description="T2 TSE", sequence="T2"),
        # Only a reformatted T2 (plus an original T1): exclude_derived removes it.
        series("P04", description="T2 COR MPR", sequence="T2", plane="coronal", is_derived=True),
        series("P04", description="T1 SE"),
        # No T2 at all.
        series("P05", description="T1 SE"),
    ]


def test_description_filter_that_removes_sessions_raises_a_question(tmp_path: Path) -> None:
    """A text filter costing a session its only match is asked about, with the ids."""
    index = _index(tmp_path / "idx", _angio_rows())
    result = select_series(index, {"sequence": ["angio"], "description": ["tof"]}, name="tof")
    assert result["n_selected_sessions"] == 5
    assert result["confirmed"] is False
    [question] = result["questions"]
    assert question["filter"] == "description"
    assert question["n_sessions"] == 1
    assert question["sessions"] == ["P06 2020-01-01"]
    assert "'MRV 3D'" in question["question"]
    assert "'tof'" in question["question"]
    assert len(question["options"]) == 2
    assert "ASK THE USER" in result["_render"]
    assert "'MRV 3D'" in result["_render"]
    assert result["next_step"].startswith("First ask the user")


def test_selection_without_losses_asks_nothing_and_names_the_review(tmp_path: Path) -> None:
    """No question when nothing was lost; the next step is the review, not a confirmation."""
    index = _index(tmp_path / "idx", _angio_rows())
    result = select_series(index, {"sequence": ["angio"]}, name="angio")
    assert result["questions"] == []
    assert result["next_step"].startswith(
        "Show this list to the user and run review_selection(manifest_path="
    )
    assert '"angio"' in result["next_step"]
    assert "Nothing is confirmed until confirm_selection" in result["next_step"]
    assert "do not copy or process its images" in result["next_step"]
    assert "NOT CONFIRMED" in result["_render"]


def test_a_filter_removing_most_sessions_is_a_deliberate_restriction(tmp_path: Path) -> None:
    """'Pre-op only' removing as many sessions as it keeps asks nothing."""
    rows = [
        series("P01", session="pre", description="T1", study_description="Preop"),
        series("P01", session="intra", description="T1", study_description="Intraop"),
        series("P02", session="pre", description="T1", study_description="Preop"),
        series("P02", session="intra", description="T1", study_description="Intraop"),
    ]
    frame = load_index(_index(tmp_path / "idx", rows))
    selection = select_from_index(frame, {"study_description": ["preop"]})
    assert len(selection.selected) == 2
    assert selection.questions == []


def test_exclude_derived_removing_the_only_candidate_is_asked_and_named(tmp_path: Path) -> None:
    """exclude_derived: a question in the selection, the series and filter in the review."""
    index = _index(tmp_path / "idx", _t2_rows())
    selected = select_series(index, {"sequence": ["T2"], "exclude_derived": True}, name="t2")
    [question] = selected["questions"]
    assert question["filter"] == "exclude_derived"
    assert question["sessions"] == ["P04 2020-01-01"]
    assert "'T2 COR MPR'" in question["question"]

    reviewed = review_selection(Path(selected["selection_path"]), ["T2"])
    assert reviewed["confirmed"] is False
    assert "Nothing is confirmed yet" in reviewed["summary"]
    assert reviewed["next_step"].startswith("NOT confirmed yet")
    table = pd.read_csv(reviewed["review_csv_path"], dtype=str, keep_default_na=False)
    p04 = table[table["subject_id"] == "P04"].iloc[0]
    assert p04["status"] == "missing"
    assert "'T2 COR MPR'" in p04["reason"]
    assert "derived/reformatted" in p04["reason"]
    assert "removed by exclude_derived" in p04["reason"]
    p05 = table[table["subject_id"] == "P05"].iloc[0]
    assert p05["status"] == "missing"
    assert "removed by" not in p05["reason"]
    assert "no T2 series in this session" in p05["reason"]
    filtered = [q for q in reviewed["questions"] if "selection filter removed" in q["question"]]
    assert len(filtered) == 1
    assert filtered[0]["sessions"] == ["P04 2020-01-01"]
    assert "1 only lack the role because a selection filter" in reviewed["summary"]


def test_review_asks_each_row_to_decide_with_its_options(tmp_path: Path) -> None:
    """A row to decide becomes a concrete question listing both series and 'exclude'."""
    rows = [
        series("P01", number=3, description="T2 Csp", sequence="T2", center_mm="0;0;0"),
        series("P01", number=7, description="T2 Tsp", sequence="T2", center_mm="0;0;-300"),
    ]
    selected = select_series(_index(tmp_path / "idx", rows), {"sequence": ["T2"]}, name="tie")
    reviewed = review_selection(Path(selected["selection_path"]), ["T2"])
    assert reviewed["counts"]["multiple_stations"] == 1
    [question] = reviewed["questions"]
    assert question["question"].startswith("P01 2020-01-01, T2:")
    assert question["options"][-1] == "exclude this subject-session"
    assert any(option.startswith("#3") for option in question["options"])
    assert any(option.startswith("#7") for option in question["options"])
    assert "ASK THE USER" in reviewed["_render"]
    assert question["question"] in reviewed["_render"]


def test_only_confirm_selection_says_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The confirmed key is false in every result before confirm_selection, true in its result."""
    index = _index(tmp_path / "idx", _t2_rows())
    selected = select_series(index, {"sequence": ["T2"], "exclude_derived": True}, name="t2")
    counted = query_index_tool(index, where={"sequence": "T2"})
    reviewed = review_selection(Path(selected["selection_path"]), ["T2"])
    assert [selected["confirmed"], counted["confirmed"], reviewed["confirmed"]] == [False] * 3
    monkeypatch.setattr("medmcp_cohort.engine.review.MIN_REVIEW_AGE_S", 0.0)
    done = confirm_selection(
        Path(reviewed["review_csv_path"]), user_reply="yes, use the reformat for P04"
    )
    assert done["confirmed"] is True
    assert done["confirmed_path"]
    reasons = {item["subject_id"]: item["reason"] for item in done["excluded"]}
    assert reasons == {
        "P04": "no T2 series left: only one removed by exclude_derived",
        "P05": "no T2 series",
    }


def test_key_fields_lead_the_result(tmp_path: Path) -> None:
    """notice, confirmed, summary, questions, next_step and _render come first."""
    index = _index(tmp_path / "idx", _angio_rows())
    first = select_series(index, {"sequence": ["angio"], "description": ["tof"]}, name="tof")
    assert list(first)[:5] == ["confirmed", "summary", "questions", "next_step", "_render"]
    # The same name again archives the first selection: the notice leads.
    again = select_series(index, {"sequence": ["angio"], "description": ["tof"]}, name="tof")
    assert again.get("notice")
    assert list(again)[:6] == list(LEADING_KEYS)
    reviewed = review_selection(Path(again["selection_path"]), ["angio"])
    assert list(reviewed)[:5] == ["confirmed", "summary", "questions", "next_step", "_render"]


def test_query_index_groups_by_dates_and_reads_date_aliases(tmp_path: Path) -> None:
    """session_date and acquisition_time are fields; acquisition_date reads as session_date."""
    rows = [
        series("P01", session="ses-1", session_date="2020-01-01", acquisition_time="10:00:00"),
        series("P01", session="ses-2", session_date="2020-06-01", acquisition_time="11:00:00"),
        series("P02", session="ses-1", session_date="2020-01-01", acquisition_time="10:00:00"),
    ]
    frame = load_index(_index(tmp_path / "idx", rows))
    by_date = query_index(frame, group_by=["session_date"])
    assert by_date.group_by == ["session_date"]
    assert by_date.groups.set_index("session_date")["n_subjects"].to_dict() == {
        "2020-01-01": 2,
        "2020-06-01": 1,
    }
    aliased = query_index(
        frame, where={"acquisition_date": "2020-01-01"}, group_by=["acquisition_time"]
    )
    assert aliased.where == {"session_date": ["2020-01-01"]}
    assert aliased.n_series == 2
    four = query_index(frame, group_by=["subject_id", "session_id", "session_date", "sequence"])
    assert len(four.groups) == 3


def test_unknown_query_field_lists_fields_and_points_to_the_selection_tools(
    tmp_path: Path,
) -> None:
    """The error lists valid fields and steers per-session questions to select/review."""
    frame = load_index(_index(tmp_path / "idx", _t2_rows()))
    with pytest.raises(ValueError, match="unknown group_by field 'scanner_room'") as caught:
        query_index(frame, group_by=["scanner_room"])
    message = str(caught.value)
    assert "session_date" in message
    assert "select_series" in message
    assert "review_selection" in message


def test_query_index_per_session_listing_points_to_review(tmp_path: Path) -> None:
    """Grouping by session says the table is no per-session pick."""
    index = _index(tmp_path / "idx", _t2_rows())
    result = query_index_tool(index, where={"sequence": "T2"}, group_by=["session_id"])
    assert "it does not pick one" in result["_render"]
    assert "review_selection" in result["_render"]
