"""The user decides open review rows; the model's own rules only order suggestions.

Synthetic index rows only: a ``prefer`` without the user's words, stations kept
together, BIDS repeat runs versus stored copies, a run and an external-table
preference, coverage flags, and replies that do not answer the open rows.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from medmcp_cohort.engine.review import (
    UnansweredRowsError,
    confirm_review,
    reply_answers,
    run_review,
)
from tests.test_review import only_row, review_of, series, write_manifest


def _repeats() -> list[dict[str, object]]:
    return [
        series(number=4, description="T1 ax", acquisition_time="10:00:00", n_slices=24),
        series(number=9, description="T1 ax repeat", acquisition_time="10:12:30", n_slices=30),
    ]


def _bids(subject: str, session: str, run: int, **values: object) -> dict[str, object]:
    name = f"sub-{subject}_ses-{session}_run-{run:02d}_T1w.nii.gz"
    row = series(
        subject=subject,
        session=f"ses-{session}",
        number=None,
        description="T1_.8x.8x.8_224Slices",
        input_kind="bids",
        path=f"/bids/sub-{subject}/ses-{session}/anat/{name}",
        center_mm=f"0;0;{run}",
    )
    row.update(values)
    return row


# --------------------------------------------------------------------------- #
# 1. prefer without the user's words only orders the suggestion
# --------------------------------------------------------------------------- #


def test_prefer_without_user_words_never_decides() -> None:
    """G2-05: a model-chosen prefer=['most_slices'] cleared a needs_decision row."""
    row = only_row(review_of(_repeats(), ["T1"], prefer=["earliest_series"], user_words=""))
    assert row.status == "needs_decision" and row.chosen is None
    assert row.suggested is not None and row.suggested["series_number"] == "4"
    assert "only ordered the suggestion" in row.reason
    plain = only_row(review_of(_repeats(), ["T1"]))
    assert plain.suggested["series_number"] == "9"  # without prefer: the default order


def test_prefer_with_user_words_decides_and_records_them() -> None:
    """A rule the user stated decides; their words are kept in the review."""
    review = review_of(
        _repeats(), ["T1"], prefer=["earliest_series"], user_words="nimm immer die erste"
    )
    row = only_row(review)
    assert row.status == "ok" and row.chosen["series_number"] == "4"
    assert "'nimm immer die erste'" in row.reason
    assert review.user_words == "nimm immer die erste" and review.rules_decide


def test_user_words_written_by_the_model_are_refused() -> None:
    """'The user wants run-01' describes the user; it is not their words."""
    with pytest.raises(ValueError, match="not the user's words"):
        review_of(_repeats(), ["T1"], prefer=["run:1"], user_words="The user wants run-01")


# --------------------------------------------------------------------------- #
# 2. Stations: all parts together
# --------------------------------------------------------------------------- #


def _sides() -> list[dict[str, object]]:
    return [
        series(number=2, description="SAG T2 LEFT", sequence="T2", plane="sagittal",
               center_mm="80;0;0"),
        series(number=3, description="SAG T2 RIGHT", sequence="T2", plane="sagittal",
               center_mm="-80;0;0"),
    ]  # fmt: skip


def test_stations_offer_all_parts_and_confirm_keeps_the_set(tmp_path: Path) -> None:
    """G2-01: both breasts are needed; 'all_parts' keeps both sides as one set."""
    row = only_row(review_of(_sides(), ["T2"]))
    assert row.status == "multiple_stations"
    assert "take all parts together" in row.reason
    _, files, _ = run_review(write_manifest(tmp_path, _sides()), ["T2"])
    override = {"subject_id": "P01", "role": "T2", "series": "all_parts"}
    confirmation = confirm_review(
        files.csv, [override], user_reply="beide Seiten bitte zusammen nehmen"
    )
    assert len(confirmation.confirmed) == 2
    assert sorted(confirmation.confirmed["part"]) == ["1 of 2", "2 of 2"]
    assert any("2 parts kept together" in w for w in confirmation.record["warnings"])
    assert confirmation.record["counts"]["decided_by"]["all parts together"] == 1


def test_all_parts_is_only_for_a_multiple_stations_row(tmp_path: Path) -> None:
    """A row of alternatives has no parts to keep together."""
    _, files, _ = run_review(write_manifest(tmp_path, _repeats()), ["T1"])
    with pytest.raises(ValueError, match="multiple_stations"):
        confirm_review(files.csv, [{"subject_id": "P01", "role": "T1", "series": "all_parts"}])


# --------------------------------------------------------------------------- #
# 3. Repeat runs are not stored copies
# --------------------------------------------------------------------------- #


def test_bids_runs_are_repeat_acquisitions_not_copies() -> None:
    """MSC: run-01 and run-02 without times are repeats, even with one affine."""
    rows = [_bids("MSC02", "struct02", 1, center_mm="0;0;0"),
            _bids("MSC02", "struct02", 2, center_mm="0;0;0")]  # fmt: skip
    row = only_row(review_of(rows, ["T1"]))
    assert row.status == "needs_decision"
    assert "repeat acquisition (run-01, run-02)" in row.reason
    assert "stored twice" not in row.reason
    assert row.candidates[0]["name_entities"] == "run-01"


def test_same_time_and_geometry_is_called_an_identical_copy() -> None:
    """Only matching acquisition time and geometry make a stored copy."""
    rows = [
        series(number=None, description="T1", acquisition_time="10:00:00"),
        series(number=None, description="T1", acquisition_time="10:00:00"),
    ]
    assert "identical copy" in only_row(review_of(rows, ["T1"])).reason
    rows[1]["acquisition_time"] = "10:20:00"
    reason = only_row(review_of(rows, ["T1"])).reason
    assert "repeat acquisition (acquired 10:00:00, 10:20:00)" in reason
    assert "copy" not in reason


# --------------------------------------------------------------------------- #
# 4. run:<n> and rank_by
# --------------------------------------------------------------------------- #


def test_run_preference_takes_run_01_only_with_user_words() -> None:
    """G2-12: 'bei Wiederholungen jeweils run-01'."""
    rows = [_bids("MSC03", "struct01", 2), _bids("MSC03", "struct01", 1)]
    asked = only_row(review_of(rows, ["T1"], prefer=["run:1"], user_words=""))
    assert asked.status == "needs_decision"
    assert asked.suggested is not None and asked.suggested["path"].endswith("run-01_T1w.nii.gz")
    decided = only_row(
        review_of(rows, ["T1"], prefer=["run:1"], user_words="bei Wiederholungen jeweils run-01")
    )
    assert decided.status == "ok" and decided.chosen["path"].endswith("run-01_T1w.nii.gz")


def test_run_preference_without_run_entities_counts_by_series_number() -> None:
    """DICOM repeats: run 2 is the second by series number."""
    rows = [series(number=9, description="T1 b"), series(number=4, description="T1 a")]
    row = only_row(review_of(rows, ["T1"], prefer=["run:2"], user_words="take the second one"))
    assert row.chosen["series_number"] == "9"
    with pytest.raises(ValueError, match="counted from 1"):
        review_of(rows, ["T1"], prefer=["run:0"])


def _mriqc(tmp_path: Path) -> Path:
    table = tmp_path / "T1w.csv"
    pd.DataFrame(
        {
            "subject_id": ["MSC01", "MSC01", "MSC02", "MSC02"],
            "session_id": ["struct01", "struct01", "struct01", "struct01"],
            "run_id": ["01", "02", "01", "02"],
            "cnr": ["2.2", "2.05", "1.70", "1.79"],
        }
    ).to_csv(table, index=False)
    return table


def test_rank_by_an_external_table_picks_the_max_per_session(tmp_path: Path) -> None:
    """G2-09: the T1w with the highest CNR from the MRIQC table, no script."""
    rows = [_bids(s, "struct01", r) for s in ("MSC01", "MSC02") for r in (1, 2)]
    spec = {"table": str(_mriqc(tmp_path)), "column": "cnr", "order": "max",
            "join": ["subject", "session", "run"]}  # fmt: skip
    review = review_of(rows, ["T1"], rank_by=spec, user_words="das T1w mit dem höchsten CNR")
    picks = {row.unit[1]: row.chosen["path"] for row in review.rows}
    assert picks["MSC01"].endswith("run-01_T1w.nii.gz")
    assert picks["MSC02"].endswith("run-02_T1w.nii.gz")
    assert review.rank_by is not None and review.rank_by["column"] == "cnr"
    unworded = review_of(rows, ["T1"], rank_by=spec)
    assert {row.status for row in unworded.rows} == {"needs_decision"}
    assert unworded.rows[1].suggested["path"].endswith("run-02_T1w.nii.gz")
    lowest = review_of(rows, ["T1"], rank_by={**spec, "order": "min"}, user_words="lowest cnr")
    assert lowest.rows[0].chosen["path"].endswith("run-02_T1w.nii.gz")


def test_rank_by_explains_a_wrong_column_or_join(tmp_path: Path) -> None:
    """Unknown columns name the table's columns."""
    table = str(_mriqc(tmp_path))
    rows = [_bids("MSC01", "struct01", 1)]
    with pytest.raises(ValueError, match="columns: subject_id"):
        review_of(rows, ["T1"], rank_by={"table": table, "column": "snr"})
    with pytest.raises(ValueError, match="join key"):
        review_of(rows, ["T1"], rank_by={"table": table, "column": "cnr", "join": ["visit"]})
    with pytest.raises(ValueError, match="several cnr values"):
        review_of(rows, ["T1"], rank_by={"table": table, "column": "cnr", "join": ["subject"]})


# --------------------------------------------------------------------------- #
# 5. Coverage: another body region, a much shorter extent
# --------------------------------------------------------------------------- #


def _ct(
    subject: str, description: str, study: str, extent: float, **values: str
) -> dict[str, object]:
    row = series(
        subject=subject,
        number=5,
        description=description,
        sequence="CT",
        modality="CT",
        study_description=study,
        extent_mm=extent,
        n_slices=int(extent / 3),
    )
    row.update(values)
    return row


def test_lung_bases_of_an_abdominal_scan_are_asked_about() -> None:
    """G2-06: C3N-00957 'LUNG 3.0 B70f' (108 mm, abdominal study) is no chest CT."""
    rows = [
        _ct("A", "CHEST LUNG", "CT CHEST WO CONTRAST", 265.0),
        _ct("B", "ThoraxRoutine 3.0 B70f", "CT CHEST W/O IV CONTRAST", 381.0, body_part="CHEST"),
        _ct("C", "CHEST 3.0 B70f", "CT CHEST W IV CONTRAST", 294.0, body_part="CHEST"),
        _ct("D", "LUNG 3.0 B70f", "CT ABDOMEN/PELVIS W IV CONTRAST", 108.0, body_part="ABDOMEN"),
    ]
    review = review_of(rows, ["CT"])
    by_subject = {row.unit[1]: row for row in review.rows}
    assert {by_subject[s].status for s in "ABC"} == {"ok"}
    flagged = by_subject["D"]
    assert flagged.status == "needs_decision" and flagged.chosen is None
    assert "coverage?" in flagged.reason
    assert "labelled abdomen" in flagged.reason and "the role is chest" in flagged.reason
    assert "108 mm" in flagged.reason


def test_the_criteria_name_the_region_of_the_role() -> None:
    """With only two sessions the selection's description says what region is wanted."""
    rows = [
        _ct("A", "CHEST LUNG", "CT CHEST", 265.0),
        _ct("D", "LUNG", "CT ABDOMEN", 250.0, body_part="ABDOMEN"),
    ]
    review = review_of(rows, ["CT"], criteria={"description": ["CHEST", "THORAX", "LUNG"]})
    flagged = {row.unit[1]: row for row in review.rows}["D"]
    assert flagged.status == "needs_decision"
    assert "from the selection criteria" in flagged.reason


# --------------------------------------------------------------------------- #
# 6. A reply that does not answer the open rows confirms nothing
# --------------------------------------------------------------------------- #


def test_a_reply_about_something_else_leaves_the_rows_open(tmp_path: Path) -> None:
    """G2-07 old arm: 'only derived, use them?' answered by 'the conventional one'."""
    rows = [series(number=20414, description="Myel konv", is_derived=True)]
    _, files, _ = run_review(write_manifest(tmp_path, rows), ["T1"])
    with pytest.raises(UnansweredRowsError, match="does not answer 1 open row"):
        confirm_review(files.csv, user_reply="Die konventionelle Rekonstruktion bitte")
    assert len(confirm_review(files.csv, user_reply="ja, passt so").confirmed) == 1


def test_an_override_the_reply_does_not_mention_stays_open(tmp_path: Path) -> None:
    """An override needs a reply that accepts, names the row, its series or a rule."""
    _, files, _ = run_review(write_manifest(tmp_path, _repeats()), ["T1"])
    pick = [{"subject_id": "P01", "role": "T1", "series": "4"}]
    with pytest.raises(UnansweredRowsError, match="still open"):
        confirm_review(files.csv, pick, user_reply="danke, und wie geht es weiter?")
    for reply in ("Serie 4 bitte", "für P01 die erste", "ok", "pro Untersuchung die erste"):
        assert len(confirm_review(files.csv, pick, user_reply=reply).confirmed) == 1


def test_reply_answers_takes_suggestions_only_when_asked(tmp_path: Path) -> None:
    """take_suggestions needs an acceptance or the word suggestion."""
    review = review_of(_repeats(), ["T1"])
    row = only_row(review)
    assert reply_answers("take the suggestions", row, None, True)
    assert reply_answers("ja", row, None, True)
    assert not reply_answers("what does CNR mean?", row, None, True)
