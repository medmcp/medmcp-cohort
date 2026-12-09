"""The review describes and decides alone only where nothing can be lost.

Synthetic index rows only: slabs and stations in every orientation, same-day
studies kept as separate sessions, true repeats, a user's rule as ``prefer``,
and the DRAFT state that every consumer refuses until ``confirm_selection``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from medmcp_cohort.engine.drafts import DraftSelectionError, draft_stem, refuse_draft
from medmcp_cohort.engine.review import (
    UnresolvedRowsError,
    confirm_review,
    overlap_share,
    run_review,
)
from medmcp_cohort.tools.batch import plan_batch
from medmcp_cohort.tools.cohort import define_cohort
from medmcp_cohort.tools.export import export_cohort
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers
from medmcp_cohort.tools.review import review_selection
from tests.test_review import only_row, review_of, series, write_manifest


def _slab(number: int, centre: str, plane: str, **values: object) -> dict[str, object]:
    """A 2D T2 slab: 30 slices of 3 mm (90 mm along the normal), 256 mm field of view."""
    row = series(
        number=number,
        description=f"T2 {plane} {number}",
        sequence="T2",
        plane=plane,
        center_mm=centre,
    )
    row.update(values)
    return row


# --------------------------------------------------------------------------- #
# Parts of the body in 3D, any orientation
# --------------------------------------------------------------------------- #


def test_sagittal_slabs_left_and_right_are_parts_not_alternatives() -> None:
    """Breast: sagittal slabs of the left and the right side, different series numbers."""
    rows = [_slab(5, "-80;0;0", "sagittal"), _slab(9, "80;0;0", "sagittal")]
    row = only_row(review_of(rows, ["T2"]))
    assert row.status == "multiple_stations"
    assert row.chosen is None and row.suggested is None
    assert len(row.tied) == 2
    assert "different parts of the body" in row.reason
    assert row.candidates[0]["siblings"][0]["overlap"] == 0.0


def test_coronal_slabs_front_and_back_are_parts() -> None:
    """Coronal slabs differ along front-back, the coronal slice normal."""
    rows = [_slab(3, "0;-60;0", "coronal"), _slab(4, "0;60;0", "coronal")]
    assert only_row(review_of(rows, ["T2"])).status == "multiple_stations"


def test_axial_stations_along_the_body_are_parts() -> None:
    """Chest and abdomen CT of one visit: axial boxes apart along head-foot."""
    rows = [
        series(number=2, description="CHEST", sequence="CT", modality="CT", center_mm="0;0;0"),
        series(number=3, description="ABD", sequence="CT", modality="CT", center_mm="0;0;-200"),
    ]
    assert only_row(review_of(rows, ["CT"])).status == "multiple_stations"


def test_an_axial_and_a_sagittal_series_of_one_region_are_alternatives() -> None:
    """Other planes over the same region are alternatives, not parts (3D, not z only)."""
    rows = [
        _slab(3, "0;0;0", "axial"),
        _slab(4, "0;0;0", "sagittal", matrix="256x256"),
    ]
    row = only_row(review_of(rows, ["T2"]))
    assert row.status == "needs_decision"
    assert row.candidates[0]["siblings"][0]["overlap"] == 1.0


def test_nifti_boxes_compare_in_one_patient_frame() -> None:
    """NIfTI centres are RAS; they are turned into LPS before overlap is measured."""
    dicom = _slab(1, "-80;0;0", "sagittal")
    nifti = _slab(2, "80;0;0", "sagittal", input_kind="bids")  # RAS +80 = LPS -80
    assert overlap_share(dicom, nifti) == 1.0
    assert overlap_share(dicom, {**nifti, "center_mm": "-80;0;0"}) == 0.0
    assert overlap_share(dicom, {**nifti, "center_mm": ""}) is None


# --------------------------------------------------------------------------- #
# Repeats: described, suggested, decided only by the user's rule
# --------------------------------------------------------------------------- #


def _repeats() -> list[dict[str, object]]:
    return [
        series(number=4, description="T1 ax", acquisition_time="10:00:00", n_slices=24),
        series(number=9, description="T1 ax repeat", acquisition_time="10:12:30", n_slices=30),
    ]


def test_true_repeats_need_a_decision_with_facts_and_a_suggestion() -> None:
    """Two acquisitions of one region are not decided by a quality rule silently."""
    row = only_row(review_of(_repeats(), ["T1"]))
    assert row.status == "needs_decision"
    assert row.chosen is None
    assert row.suggested is not None and row.suggested["series_number"] == "9"
    assert "suggestion: #9" in row.reason
    first, second = row.candidates
    assert (first["n_slices"], second["n_slices"]) == ("24", "30")
    assert first["siblings"][0]["time_gap_min"] == -12.5
    assert second["siblings"][0]["time_gap_min"] == 12.5
    assert first["siblings"][0]["overlap"] == 1.0  # the shorter lies within the longer


def test_a_users_rule_is_an_argument_the_tool_applies() -> None:
    """'The one with most images' is prefer=['most_slices']; the reason says so."""
    row = only_row(review_of(_repeats(), ["T1"], prefer=["most_slices"]))
    assert row.status == "ok"
    assert row.chosen["series_number"] == "9"
    assert "most_slices" in row.reason and "images 30" in row.reason
    tie = [series(number=4, description="a"), series(number=9, description="b")]
    still = only_row(review_of(tie, ["T1"], prefer=["most_slices"]))
    assert still.status == "needs_decision"
    assert "the user's rule did not decide" in still.reason


def test_lossless_rules_still_decide_alone() -> None:
    """Localizer, reformat next to its original, requested plane: no question."""
    rows = [
        series(number=1, description="loc", is_localizer=True),
        series(number=2, description="T1 ax"),
        series(number=3, description="T1 ax MPR", is_derived=True),
        series(number=4, description="T1 cor", plane="coronal"),
    ]
    row = only_row(review_of(rows, ["T1"], criteria={"plane": ["axial"]}))
    assert row.status == "ok"
    assert row.chosen["description"] == "T1 ax"


# --------------------------------------------------------------------------- #
# Same-day studies the index keeps as separate sessions
# --------------------------------------------------------------------------- #


def _ct(session: str, number: int, n: int, *, date: str, study: str) -> dict[str, object]:
    return series(
        number=number,
        session=session,
        description="CHEST",
        sequence="CT",
        modality="CT",
        n_slices=n,
        voxel_z_mm=2.5,
        slice_thickness_mm=2.5,
        session_date=date,
        study_uid=study,
    )


@pytest.mark.parametrize(
    ("sessions", "date"),
    [
        (("2001-01-02_baseline", "2001-01-02_repeat"), "2001-01-02"),
        (("1.2.9.1", "1.2.9.2"), ""),  # no date: each StudyInstanceUID is a session
    ],
)
def test_same_day_studies_are_compared_not_counted_twice(
    sessions: tuple[str, str], date: str
) -> None:
    """A 13-image partial study and the 110-image full one of the same day."""
    rows = [
        _ct(sessions[0], 2, 13, date=date, study="1.2.9.1"),
        _ct(sessions[1], 2, 110, date=date, study="1.2.9.2"),
    ]
    review = review_of(rows, ["CT"])
    assert [row.status for row in review.rows] == ["needs_decision", "needs_decision"]
    partial = next(row for row in review.rows if row.unit[2] == sessions[0])
    assert "same_visit?" in partial.reason
    assert "110 slices" in partial.same_visit[0]
    assert partial.suggested is not None and partial.chosen is None
    separate = review_of(rows, ["CT"], check_same_visit=False)
    assert [row.status for row in separate.rows] == ["ok", "ok"]


def test_different_days_are_not_flagged() -> None:
    """Sessions on different dates are separate visits."""
    rows = [
        _ct("2001-01-02", 2, 13, date="2001-01-02", study="1.2.9.1"),
        _ct("2001-03-02", 2, 110, date="2001-03-02", study="1.2.9.2"),
    ]
    assert [row.status for row in review_of(rows, ["CT"]).rows] == ["ok", "ok"]


def test_one_visit_keeps_the_full_study(tmp_path: Path) -> None:
    """Exclude the partial session, take the full one by its suggestion."""
    rows = [
        _ct("2001-01-02_a", 2, 13, date="2001-01-02", study="1.2.9.1"),
        _ct("2001-01-02_b", 2, 110, date="2001-01-02", study="1.2.9.2"),
    ]
    _, files, _ = run_review(write_manifest(tmp_path, rows), ["CT"])
    with pytest.raises(UnresolvedRowsError, match="same_visit"):
        confirm_review(files.csv)
    done = confirm_review(
        files.csv,
        [
            {"subject_id": "P01", "session_id": "2001-01-02_a", "role": "CT", "series": "exclude"},
            {
                "subject_id": "P01",
                "session_id": "2001-01-02_b",
                "role": "CT",
                "series": "suggested",
            },
        ],
    )
    assert done.confirmed["n_slices"].tolist() == ["110"]
    assert done.record["excluded"][0]["session_id"] == "2001-01-02_a"


# --------------------------------------------------------------------------- #
# DRAFT on disk; the final list only from confirm_selection
# --------------------------------------------------------------------------- #


def test_review_files_are_drafts_and_suggestions_need_the_user(tmp_path: Path) -> None:
    """Names and content say DRAFT; take_suggestions and 'suggested' are explicit."""
    _, files, record = run_review(write_manifest(tmp_path, _repeats()), ["T1"])
    assert files.csv.name.endswith("_review_DRAFT.csv")
    assert record["status"].startswith("DRAFT - not confirmed")
    assert draft_stem(files.csv) == (tmp_path, "sel")
    assert not (tmp_path / "sel_confirmed.csv").exists()
    with pytest.raises(UnresolvedRowsError):
        confirm_review(files.csv)
    done = confirm_review(files.csv, take_suggestions=True)
    assert done.confirmed["series_number"].tolist() == ["9.0"]
    assert done.record["decisions"][0]["decided_by"] == "suggestion accepted"
    assert done.record["take_suggestions"] is True


def test_a_review_written_by_the_old_rules_is_not_confirmed(tmp_path: Path) -> None:
    """A pre-v4 review picked silently; it must be reviewed again."""
    _, _, record = run_review(write_manifest(tmp_path, [series()]), ["T1"])
    legacy = tmp_path / "old_review.json"
    legacy.write_text(json.dumps({**record, "rule_version": "3"}), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be confirmed"):
        confirm_review(tmp_path / "old_review.csv")


def _draft(tmp_path: Path) -> Path:
    _, files, _ = run_review(write_manifest(tmp_path / "sel", _repeats()), ["T1"])
    return files.csv


def _ingest(draft: Path, out: Path) -> object:
    return ingest_table(draft, out)


def _merge(draft: Path, out: Path) -> object:
    return merge_biomarkers(out / "c.h5ad", draft, "subject_id", out)


def _define(draft: Path, out: Path) -> object:
    return define_cohort(draft, [], output_dir=out)


def _export(draft: Path, out: Path) -> object:
    return export_cohort(draft, out)


def _plan(draft: Path, out: Path) -> object:
    return plan_batch(draft, out, {"t1": "*"}, out)


@pytest.mark.parametrize("call", [_ingest, _merge, _define, _export, _plan])
def test_consumers_refuse_a_draft_naming_the_confirm_call(
    tmp_path: Path, call: Callable[[Path, Path], object]
) -> None:
    """Every cohort tool that reads a table or selection refuses the draft review."""
    draft = _draft(tmp_path)
    with pytest.raises(DraftSelectionError, match=r"DRAFT.*confirm_selection\(review_path="):
        call(draft, tmp_path)


def test_a_renamed_draft_is_still_recognised(tmp_path: Path) -> None:
    """By content: the draft_status column, or a review_selection record."""
    draft = _draft(tmp_path)
    copy = tmp_path / "picks.csv"
    copy.write_text(draft.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(DraftSelectionError, match=r"picks\.csv is a DRAFT"):
        refuse_draft([copy], what="ingest_table")
    record = tmp_path / "record.json"
    record.write_text(
        draft.with_name("sel_review_DRAFT.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(DraftSelectionError):
        refuse_draft([record], what="flow_diagram")
    plain = tmp_path / "clinical.csv"
    pd.DataFrame({"subject_id": ["P01"], "age": [50]}).to_csv(plain, index=False)
    refuse_draft([plain, None, tmp_path], what="ingest_table")


def test_the_tool_result_is_a_draft_with_facts_questions_and_the_confirm_call(
    tmp_path: Path,
) -> None:
    """Confirmed false, draft true, options with slice counts, the exact next call."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    index = index_dir / "series_index.csv"
    from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS
    from medmcp_cohort.tools.dataset import select_series

    rows = [
        *_repeats(),
        series("P02", number=4, description="T1 a", n_slices=20),
        series("P02", number=5, description="T1 b", n_slices=40),
    ]
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(index, index=False)
    selected = select_series(index, {"sequence": ["T1"]}, output_dir=tmp_path / "w", name="s")
    result = review_selection(Path(selected["selection_path"]), ["T1"])
    assert result["confirmed"] is False and result["draft"] is True
    assert result["review_csv_path"].endswith("s_review_DRAFT.csv")
    assert f"confirm_selection(review_path='{result['review_csv_path']}'" in result["next_step"]
    assert "ja, passt so" in result["next_step"]
    brief = result["needs_decision"][0]
    assert all("slices" in option for option in brief["options"])
    assert brief["suggestion"]
    rule = result["questions"][-1]
    assert rule["question"].startswith("Or one rule for these 2 rows")
    assert "prefer=['most_slices']" in rule["options"][0]
    assert "most_slices" in result["preferences"]
    unworded = review_selection(Path(selected["selection_path"]), ["T1"], prefer=["most_slices"])
    assert unworded["counts"]["ok"] == 0 and unworded["rules_decided"] is False
    assert "only ordered the suggestions; it decided nothing" in unworded["summary"]
    ruled = review_selection(
        Path(selected["selection_path"]),
        ["T1"],
        prefer=["most_slices"],
        user_words="nimm jeweils die mit den meisten Bildern",
    )
    assert ruled["counts"]["ok"] == 2 and ruled["rules_decided"] is True
    assert ruled["prefer"] == ["most_slices"]
    assert (
        "decided by the user's rule 'nimm jeweils die mit den meisten Bildern'"
        in (ruled["summary"])
    )
