"""Selecting by series and study description, per-visit requirements, group counts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS
from medmcp_cohort.engine.dataset_query import (
    load_index,
    parse_text_patterns,
    select_from_index,
    summarize_index,
    text_mask,
)
from medmcp_cohort.tools.dataset import VisitRequirement, select_series, summarize_dataset

#: (subject, study description, series description, modality, object kind)
_SERIES = [
    ("R1", "Preop", "3D_AX_T1_postcontrast", "MR", "image"),
    ("R1", "Preop", "tumor seg - MR ref: 3D_AX_T1_postcontrast", "SEG", "mask"),
    ("R1", "Intraop", "2D_AX_T2_BLADE", "MR", "image"),
    ("R1", "Intraop", "tumor_residual seg - MR ref: 2D_AX_T2_BLADE", "SEG", "mask"),
    # Pre-op tumour segmentation, no residual: meets the first item only.
    ("R2", "Preop", "3D_AX_T1_postcontrast", "MR", "image"),
    ("R2", "Preop", "Tumor Seg - MR ref: 3D_SAG_T2_FLAIR", "SEG", "mask"),
    ("R2", "Intraop", "2D_AX_T2_BLADE", "MR", "image"),
    # Tumour segmentation on the intra-op study only, residual there too.
    ("R3", "Preop", "3D_AX_T1_postcontrast", "MR", "image"),
    ("R3", "Intraop", "2D_AX_T2_BLADE", "MR", "image"),
    ("R3", "Intraop", "tumor seg - MR ref: 2D_AX_T2_BLADE", "SEG", "mask"),
    ("R3", "Intraop", "tumor_residual seg - MR ref: 2D_AX_T2_BLADE", "SEG", "mask"),
    # Pre-op study only.
    ("R4", "Preop", "3D_AX_T1_postcontrast", "MR", "image"),
    ("R4", "Preop", "tumor seg - MR ref: 3D_AX_T1_postcontrast", "SEG", "mask"),
]


def _write_index(folder: Path, series: list[tuple[str, str, str, str, str]] = _SERIES) -> Path:
    """A minimal ``series_index.csv``: one session (study) per study description."""
    records: list[dict[str, object]] = []
    for number, (subject, study, description, modality, kind) in enumerate(series, 1):
        row: dict[str, object] = dict.fromkeys(INDEX_COLUMNS, "")
        session_index = 1 if study == "Preop" else 2
        row.update(
            dataset="remind",
            subject_id=subject,
            session_id=f"1982-12-25_{study}",
            session_date="1982-12-25",
            session_index=session_index,
            study_uid=f"{subject}.{study}",
            study_description=study,
            series_uid=f"{subject}.{study}.{number}",
            series_number=number,
            path=f"{subject}/{study}/{number}",
            input_kind="dicom",
            modality=modality,
            series_description=description,
            sequence="segmentation" if kind == "mask" else "T1",
            contrast="unknown",
            plane="axial",
            is_localizer=False,
            is_derived=False,
            object_kind=kind,
        )
        records.append(row)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "series_index.csv"
    pd.DataFrame(records, columns=pd.Index(INDEX_COLUMNS)).to_csv(path, index=False)
    return path


_D6_ITEMS = [
    {"study_description": "preop", "description": "tumor seg"},
    {"study_description": "intraop", "description": "tumor_residual seg"},
]


def test_require_in_visits_counts_each_item_and_all(tmp_path: Path) -> None:
    """Each item may be met in a different visit; counts are per item and together."""
    selection = select_from_index(
        load_index(_write_index(tmp_path)), {"require_in_visits": _D6_ITEMS}
    )
    assert [item["n_subjects"] for item in selection.visit_requirements] == [3, 2]
    assert [item["n_subjects_without"] for item in selection.visit_requirements] == [1, 2]
    assert selection.n_subjects_meeting_all_visit_requirements == 1
    assert sorted(set(selection.selected["subject_id"])) == ["R1"]
    # Masks are counted by the requirement but held back from the manifest.
    assert set(selection.selected["object_kind"]) == {"image"}
    assert selection.flow[-2]["criterion"] == (
        "subject has a series described as 'tumor seg' in a visit described as 'preop'"
    )
    assert [step["subjects_left"] for step in selection.flow[-2:]] == [3, 1]


def test_select_series_tool_reports_visit_requirements(tmp_path: Path) -> None:
    """The tool result says the per-item and combined subject counts in its sentence."""
    _write_index(tmp_path / "idx")
    items: list[VisitRequirement] = [
        {"study_description": ["preop"], "description": ["tumor seg"]},
        {"study_description": ["intraop"], "description": ["tumor_residual seg"]},
    ]
    result = select_series(tmp_path / "idx", {"require_in_visits": items, "include_masks": True})
    assert result["n_subjects_meeting_all_visit_requirements"] == 1
    assert "Of 4 subjects, 3 have a series described as 'tumor seg'" in result["summary"]
    assert "; 1 have all of these." in result["summary"]
    assert result["n_selected_series"] == 4  # all of R1, masks included
    saved = json.loads(Path(result["criteria_path"]).read_text())
    assert saved["criteria"]["require_in_visits"] == [
        {"study_description": ["preop"], "description": ["tumor seg"]},
        {"study_description": ["intraop"], "description": ["tumor_residual seg"]},
    ]


def test_description_and_study_description_filter_series(tmp_path: Path) -> None:
    """Case-insensitive substrings, any of a list, combined with other criteria."""
    frame = load_index(_write_index(tmp_path))
    selection = select_from_index(
        frame, {"description": ["TUMOR SEG"], "study_description": "pre", "include_masks": True}
    )
    assert sorted(selection.selected["subject_id"]) == ["R1", "R2", "R4"]
    assert selection.flow[-2]["criterion"] == "series description matches 'TUMOR SEG'"
    assert selection.flow[-1]["criterion"] == "visit (study) described as 'pre'"

    # Without include_masks the segmentations are held back and counted.
    held = select_from_index(frame, {"description": "tumor seg"})
    assert held.selected.empty
    assert held.n_masks_held_back == 4

    either = select_from_index(
        frame, {"description": ["t2_blade", "t1_post"], "modality": "MR", "study_description": "op"}
    )
    assert len(either.selected) == 7


def test_regex_patterns(tmp_path: Path) -> None:
    """``re:`` makes a pattern a case-insensitive regular expression."""
    frame = load_index(_write_index(tmp_path))
    selection = select_from_index(frame, {"description": "re:^tumor seg", "include_masks": True})
    assert len(selection.selected) == 4
    assert bool(text_mask(pd.Series(["Tumor_Residual seg"]), ["re:residual\\s+seg"]).iloc[0])
    with pytest.raises(ValueError, match="invalid regular expression"):
        parse_text_patterns("re:([", "description")


def test_study_description_falls_back_to_session_label(tmp_path: Path) -> None:
    """Without a study description (BIDS), the session label describes the visit."""
    path = _write_index(tmp_path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["study_description"] = ""
    frame["session_id"] = "ses-" + frame["session_id"].str.split("_").str[1].str.lower()
    frame.to_csv(path, index=False)
    selection = select_from_index(load_index(path), {"require_in_visits": _D6_ITEMS})
    assert selection.n_subjects_meeting_all_visit_requirements == 1


@pytest.mark.parametrize(
    ("criteria", "message"),
    [
        ({"require_in_visits": []}, "at least one item"),
        ({"require_in_visits": ["tumor seg"]}, "must be an object"),
        ({"require_in_visits": [{"series": "x"}]}, "Valid keys"),
        ({"require_in_visits": [{}]}, "is empty"),
        ({"require_in_visits": [{"sequence": "T9"}]}, "Valid sequences"),
        ({"description": []}, "at least one text"),
    ],
)
def test_invalid_criteria_fail_clearly(
    tmp_path: Path, criteria: dict[str, object], message: str
) -> None:
    """Malformed description and visit criteria name what is wrong."""
    frame = load_index(_write_index(tmp_path))
    with pytest.raises(ValueError, match=message):
        select_from_index(frame, criteria)


def test_visit_item_with_sequence_and_modality(tmp_path: Path) -> None:
    """An item can name a sequence and a modality for the same series."""
    frame = load_index(_write_index(tmp_path))
    selection = select_from_index(
        frame,
        {
            "require_in_visits": [
                {"study_description": "intraop", "modality": "mr", "sequence": "T1"},
                {"study_description": "preop", "modality": "SEG"},
            ]
        },
    )
    assert selection.visit_requirements[0]["requirement"] == (
        "a T1 series (modality MR) in a visit described as 'intraop'"
    )
    assert [item["n_subjects"] for item in selection.visit_requirements] == [3, 3]
    assert selection.n_subjects_meeting_all_visit_requirements == 2


def test_summarize_group_by_study_description(tmp_path: Path) -> None:
    """Counts per study description and subjects per combination of descriptions."""
    summary = summarize_index(load_index(_write_index(tmp_path)), group_by="study_description")
    assert summary.facts["groups"] == [
        {"study_description": "Preop", "n_subjects": 4, "n_sessions": 4, "n_series": 7},
        {"study_description": "Intraop", "n_subjects": 3, "n_sessions": 3, "n_series": 6},
    ]
    assert summary.facts["group_combinations"] == {"Intraop + Preop": 3, "Preop": 1}
    with pytest.raises(ValueError, match="Valid values"):
        summarize_index(load_index(tmp_path / "series_index.csv"), group_by="scanner")


def test_summarize_dataset_tool_group_by(tmp_path: Path) -> None:
    """The tool writes the group table and leaves the fields None without group_by."""
    _write_index(tmp_path / "idx")
    result = summarize_dataset(tmp_path / "idx", group_by="study_description")
    assert result["group_combinations"] == {"Intraop + Preop": 3, "Preop": 1}
    assert result["groups_path"] is not None
    assert Path(result["groups_path"]).is_file()
    assert "| Preop | 4 | 4 | 7 |" in result["groups_table_markdown"]
    assert "GROUPS" in result["_render"]

    plain = summarize_dataset(tmp_path / "idx")
    assert plain["groups"] is None
    assert plain["group_combinations"] is None
    assert plain["groups_table_markdown"] == ""
