"""Tests for flow_diagram: counts from the selection files, box texts, rendering."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from medmcp_cohort.engine.flow import box_texts, build_flow, counts_frame
from medmcp_cohort.tools.cohort import define_cohort
from medmcp_cohort.tools.dataset import index_dataset, select_series
from medmcp_cohort.tools.flow import FlowSource, flow_diagram
from medmcp_cohort.tools.ingest import ingest_table
from tests.dataset_fixtures import bids_tree

# s1: one session (2 series); s2: two sessions (2 + 2); s3: one session (2).
_MANIFEST = [
    ("s1", "ses-1", "u1a", "/d/s1/ses-1/t1.nii.gz"),
    ("s1", "ses-1", "u1b", "/d/s1/ses-1/t2.nii.gz"),
    ("s2", "ses-1", "u2a", "/d/s2/ses-1/t1.nii.gz"),
    ("s2", "ses-1", "u2b", "/d/s2/ses-1/t2.nii.gz"),
    ("s2", "ses-2", "u2c", "/d/s2/ses-2/t1.nii.gz"),
    ("s2", "ses-2", "u2d", "/d/s2/ses-2/t2.nii.gz"),
    ("s3", "ses-1", "u3a", "/d/s3/ses-1/t1.nii.gz"),
    ("s3", "ses-1", "u3b", "/d/s3/ses-1/t2.nii.gz"),
]


def _step(
    criterion: str, left: tuple[int, int, int], removed: tuple[int, int, int]
) -> dict[str, object]:
    return {
        "criterion": criterion,
        "subjects_left": left[0],
        "sessions_left": left[1],
        "series_left": left[2],
        "subjects_removed": removed[0],
        "sessions_removed": removed[1],
        "series_removed": removed[2],
        "series_dropped_as_unknown": 0,
    }


def _selection(folder: Path, *, with_flow: bool = True) -> Path:
    """A select_series output: criteria JSON with its flow plus the manifest."""
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            dict(zip(("subject_id", "session_id", "series_uid", "path"), row, strict=True))
            for row in _MANIFEST
        ]
    ).to_csv(folder / "sel_series.csv", index=False)
    record: dict[str, object] = {"index_path": str(folder / "missing.csv"), "criteria": {}}
    if with_flow:
        record["flow"] = [
            _step("all series in the index", (5, 9, 30), (0, 0, 0)),
            _step("exclude localizers and calibration scans", (5, 9, 30), (0, 0, 0)),
            _step("plane in ['axial']", (4, 6, 12), (1, 3, 18)),
            _step("session holds all of ['T1', 'T2']", (3, 4, 8), (1, 2, 4)),
        ]
    path = folder / "sel_criteria.json"
    path.write_text(json.dumps(record))
    return path


def _exclusions(path: Path) -> Path:
    pd.DataFrame(
        [
            {"subject_id": "s1", "session_id": "", "series_uid": "", "reason": "failed QC"},
            {
                "subject_id": "s2",
                "session_id": "ses-2",
                "series_uid": "",
                "reason": "failed segmentation",
            },
            {"subject_id": "s3", "session_id": "", "series_uid": "u3b", "reason": "motion"},
            # Listed again under a later reason: counted under the first only.
            {"subject_id": "s1", "session_id": "", "series_uid": "", "reason": "motion"},
            {"subject_id": "s9", "session_id": "", "series_uid": "", "reason": "failed QC"},
        ]
    ).to_csv(path, index=False)
    return path


def test_selection_then_exclusions_counts_every_unit(tmp_path: Path) -> None:
    """Exclusions are counted against what the selection left, per reason and unit."""
    criteria = _selection(tmp_path / "sel")
    flow = build_flow(
        [
            {"kind": "selection", "path": str(criteria)},
            {"kind": "exclusions", "path": str(_exclusions(tmp_path / "qc.csv"))},
        ]
    )
    assert flow.units == ("subjects", "sessions", "series")
    first, last = flow.steps[0], flow.steps[-1]
    assert first.remaining.as_dict() == {"subjects": 5, "sessions": 9, "series": 30}
    assert flow.steps[3].remaining.as_dict() == {"subjects": 3, "sessions": 4, "series": 8}
    assert last.remaining.as_dict() == {"subjects": 2, "sessions": 2, "series": 3}
    assert last.excluded.as_dict() == {"subjects": 1, "sessions": 2, "series": 5}
    assert [(r.reason, r.excluded.as_dict()) for r in last.reasons] == [
        ("failed QC", {"subjects": 1, "sessions": 1, "series": 2}),
        ("failed segmentation", {"subjects": 0, "sessions": 1, "series": 2}),
        ("motion", {"subjects": 0, "sessions": 0, "series": 1}),
    ]
    assert len(flow.warnings) == 1
    assert "1 of 5 rows match nothing" in flow.warnings[0]
    assert "s9" in flow.warnings[0]


def test_box_texts_state_units_and_reasons(tmp_path: Path) -> None:
    """Main boxes carry what is left; side boxes what was removed, per reason."""
    criteria = _selection(tmp_path / "sel")
    qc = _exclusions(tmp_path / "qc.csv")
    flow = build_flow(
        [
            {"kind": "selection", "path": str(criteria)},
            {"kind": "exclusions", "path": str(qc), "label": "Image quality"},
        ]
    )
    boxes = box_texts(flow, final_label="Analysed", source_tags={str(qc): "[2]"})
    # The localizer step removed nothing and is not drawn.
    assert [index for _, _, index in boxes] == [0, 2, 3, 4]
    assert boxes[0] == ("All series in the index\n5 subjects, 9 sessions, 30 series", None, 0)
    assert boxes[1][0] == "Remaining\n4 subjects, 6 sessions, 12 series"
    assert boxes[1][1] == "Plane in ['axial']\nExcluded: 1 subject, 3 sessions, 18 series"
    main, side, _ = boxes[-1]
    assert main == "Analysed\n2 subjects, 2 sessions, 3 series"
    assert side == (
        "Image quality [2]\n"
        "Excluded: 1 subject, 2 sessions, 5 series\n"
        "- failed QC: 1 subject, 1 session, 2 series\n"
        "- failed segmentation: 0 subjects, 1 session, 2 series\n"
        "- motion: 0 subjects, 0 sessions, 1 series"
    )
    every = box_texts(flow, show_empty_steps=True)
    assert len(every) == len(flow.steps)


def test_counts_frame_has_a_row_per_step_and_reason(tmp_path: Path) -> None:
    """The counts CSV: step totals with an empty reason, then one row per reason."""
    flow = build_flow(
        [
            {"kind": "selection", "path": str(_selection(tmp_path / "sel"))},
            {"kind": "exclusions", "path": str(_exclusions(tmp_path / "qc.csv"))},
        ]
    )
    frame = counts_frame(flow)
    assert len(frame) == len(flow.steps) + 3
    totals = frame[frame["reason"] == ""]
    assert totals["n_subjects"].tolist() == [5, 5, 4, 3, 2]
    assert totals["excluded_series"].tolist()[1:] == [0, 18, 4, 5]
    assert pd.isna(totals["excluded_series"].tolist()[0])
    qc = frame[frame["reason"] == "failed QC"].iloc[0]
    assert (qc["excluded_subjects"], qc["excluded_sessions"], qc["excluded_series"]) == (1, 1, 2)


def test_findings_need_kinds_and_match_paths_and_folders(tmp_path: Path) -> None:
    """Chosen check_dataset findings exclude the series (or folder) they point to."""
    criteria = _selection(tmp_path / "sel")
    findings = tmp_path / "discrepancies.csv"
    pd.DataFrame(
        [
            {
                "severity": "warning",
                "kind": "plane_name_vs_orientation",
                "subject_id": "s2",
                "session_id": "ses-1",
                "series": "t1",
                "path": "/d/s2/ses-1/t1.nii.gz",
            },
            {
                "severity": "error",
                "kind": "missing_images",
                "subject_id": "s3",
                "session_id": "ses-1",
                "series": "",
                "path": "/d/s3/ses-1",
            },
            {
                "severity": "info",
                "kind": "protocol_outlier",
                "subject_id": "s1",
                "session_id": "ses-1",
                "series": "t1",
                "path": "/d/s1/ses-1/t1.nii.gz",
            },
        ]
    ).to_csv(findings, index=False)
    selection: FlowSource = {"kind": "selection", "path": str(criteria)}
    with pytest.raises(ValueError, match="kinds"):
        build_flow([dict(selection), {"kind": "findings", "path": str(findings)}])
    flow = build_flow(
        [
            dict(selection),
            {
                "kind": "findings",
                "path": str(findings),
                "kinds": ["plane_name_vs_orientation", "missing_images", "protocol_outlier"],
                "severities": ["error", "warning"],
            },
        ]
    )
    last = flow.steps[-1]
    assert last.label.startswith("check_dataset findings")
    assert last.excluded.as_dict() == {"subjects": 1, "sessions": 1, "series": 3}
    assert [r.reason for r in last.reasons] == ["plane_name_vs_orientation", "missing_images"]


def test_source_order_and_file_errors(tmp_path: Path) -> None:
    """Exclusions need a population; a selection must come first; runs must agree."""
    criteria = _selection(tmp_path / "sel")
    qc = _exclusions(tmp_path / "qc.csv")
    with pytest.raises(ValueError, match="population"):
        build_flow([{"kind": "exclusions", "path": str(qc)}])
    with pytest.raises(ValueError, match="first source"):
        build_flow(
            [
                {"kind": "selection", "path": str(criteria)},
                {"kind": "selection", "path": str(criteria)},
            ]
        )
    with pytest.raises(ValueError, match="not a select_series output"):
        build_flow([{"kind": "selection", "path": str(qc)}])
    with pytest.raises(ValueError, match="kind must be"):
        build_flow([{"kind": "bogus", "path": str(qc)}])
    manifest = pd.read_csv(tmp_path / "sel" / "sel_series.csv").iloc[:-1]
    manifest.to_csv(tmp_path / "sel" / "sel_series.csv", index=False)
    with pytest.raises(ValueError, match="different runs"):
        build_flow([{"kind": "selection", "path": str(criteria)}])


def _clinical_cohort(tmp_path: Path, subjects: list[str], ages: list[int]) -> str:
    table = tmp_path / "clinical.csv"
    pd.DataFrame({"subject": subjects, "Age": ages}).to_csv(table, index=False)
    return ingest_table(table, tmp_path / "w", index_col="subject")["anndata_path"]


def test_define_cohort_flow_alone_and_after_a_selection(tmp_path: Path) -> None:
    """define_cohort writes its flow; it starts a diagram or follows a selection.

    After a selection its ids are matched to the imaging subjects and its
    exclusions counted in every unit.
    """
    h5ad = _clinical_cohort(tmp_path, ["1", "2", "3", "4"], [30, 70, 45, 50])
    result = define_cohort(
        Path(h5ad), tmp_path / "out", [{"variable": "Age", "op": "<", "value": 60}]
    )
    record = json.loads(Path(result["flow_path"]).read_text())
    assert record["unit"] == "subjects"
    assert record["steps"][1]["excluded"] == [["2", ""]]

    alone = build_flow([{"kind": "cohort", "path": result["flow_path"]}])
    assert alone.units == ("subjects",)
    assert [s.remaining.subjects for s in alone.steps] == [4, 3]

    criteria = _selection(tmp_path / "sel")  # imaging subjects s1, s2, s3
    chained = build_flow(
        [
            {"kind": "selection", "path": str(criteria)},
            {"kind": "cohort", "path": result["flow_path"]},
        ]
    )
    linked, age = chained.steps[-2], chained.steps[-1]
    # All three imaging subjects have a clinical record (matched by their digits).
    assert linked.excluded.as_dict() == {"subjects": 0, "sessions": 0, "series": 0}
    assert "matched by" in linked.note
    # Subject 2 (age 70) has two sessions with two series each.
    assert age.excluded.as_dict() == {"subjects": 1, "sessions": 2, "series": 4}
    assert age.remaining.as_dict() == {"subjects": 2, "sessions": 2, "series": 4}


def test_flow_diagram_writes_figures_and_counts(tmp_path: Path) -> None:
    """Rendering smoke test: PNG, SVG, PDF and the counts CSV, sources named."""
    criteria = _selection(tmp_path / "sel")
    qc = _exclusions(tmp_path / "qc.csv")
    result = flow_diagram(
        [
            {"kind": "selection", "path": str(criteria)},
            {"kind": "exclusions", "path": str(qc), "label": "Image quality"},
        ],
        tmp_path / "fig",
        title="Toy study",
    )
    assert result["summary"] == (
        "From 5 subjects, 9 sessions, 30 series at the start to 2 subjects, 2 sessions, "
        "3 series after 4 steps from 2 source file(s)."
    )
    assert result["units"] == ["subjects", "sessions", "series"]
    assert Path(result["png_path"]).read_bytes()[:4] == b"\x89PNG"
    assert Path(result["pdf_path"]).read_bytes()[:4] == b"%PDF"
    assert "<svg" in Path(result["svg_path"]).read_text()
    assert "Image quality [2]" in Path(result["svg_path"]).read_text()
    counts = pd.read_csv(result["counts_path"], keep_default_na=False)
    assert counts["step"].max() == 5
    assert [step["shown"] for step in result["steps"]] == [True, False, True, True, True]
    assert result["steps"][-1]["source"] == f"[2] exclusions: {qc}"
    assert "| 5 | [2] | Image quality | failed QC |" in result["counts_table_markdown"]
    assert str(criteria) in result["_render"]
    assert len(result["warnings"]) == 1


def test_real_selection_records_its_flow(tmp_path: Path) -> None:
    """select_series stores its flow; an older criteria file is recomputed from the index."""
    root = bids_tree(tmp_path / "bids")
    out = tmp_path / "work"
    index_dataset(root, out)
    selected = select_series(out, {"sequence": ["T1"]}, output_dir=out)
    record = json.loads(Path(selected["criteria_path"]).read_text())
    assert record["flow"] == selected["flow"]

    result = flow_diagram(
        [{"kind": "selection", "path": selected["selection_path"]}], tmp_path / "fig"
    )
    last = result["steps"][-1]["remaining"]
    assert last == {
        "subjects": selected["n_selected_subjects"],
        "sessions": selected["n_selected_sessions"],
        "series": selected["n_selected_series"],
    }
    del record["flow"]
    Path(selected["criteria_path"]).write_text(json.dumps(record))
    again = flow_diagram(
        [{"kind": "selection", "path": selected["criteria_path"]}], tmp_path / "fig2"
    )
    assert again["steps"] == result["steps"]
