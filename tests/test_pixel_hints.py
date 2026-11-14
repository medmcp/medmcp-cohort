"""Pixel second opinion: hints next to the header label, never instead of it.

The image model is not run here; a stub stands in for BiomedCLIP.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from medmcp_cohort.engine import pixels
from medmcp_cohort.engine.dataset_query import load_index, resolve_index_path
from medmcp_cohort.engine.pixels import (
    PIXEL_HINTS_FILENAME,
    PIXEL_SOURCE,
    SEQUENCE_HINT_MIN_P,
    SEQUENCE_PROMPTS,
    RegionClassifier,
    RegionGuess,
    hint_text,
    second_opinion,
)
from medmcp_cohort.tools.dataset import (
    check_dataset,
    index_dataset,
    pixel_second_opinion,
    summarize_dataset,
)
from tests.dataset_fixtures import write_series

SURE = min(0.99, SEQUENCE_HINT_MIN_P + 0.05)
UNSURE = SEQUENCE_HINT_MIN_P - 0.05


def probs(top: str, p: float) -> dict[str, float]:
    """Sequence probabilities with *top* at *p* and the rest shared out."""
    rest = (1.0 - p) / (len(SEQUENCE_PROMPTS) - 1)
    return {name: (p if name == top else rest) for name in SEQUENCE_PROMPTS}


class StubModel:
    """Answers region and sequence from a queue, one entry per series."""

    def __init__(self, answers: Sequence[tuple[str, float, dict[str, float]]]) -> None:
        """Remember the answers in order."""
        self.answers = list(answers)
        self.calls = 0

    def region_and_sequence(
        self, images: Sequence[Any], modality: str
    ) -> tuple[RegionGuess, dict[str, float]]:
        """The next queued answer."""
        region, p, sequence = self.answers[self.calls]
        self.calls += 1
        return RegionGuess(region, p, "neck", 1 - p), sequence


def row(**values: str) -> dict[str, str]:
    """An index row of an MR series with an unknown sequence and no body region."""
    base = {
        "series_uid": "1.2.3",
        "path": "/data/s1",
        "input_kind": "dicom",
        "modality": "MR",
        "object_kind": "image",
        "is_localizer": "False",
        "sequence": "unknown",
        "sequence_confidence": "low",
        "body_part": "",
        "series_description": "WIP 501",
        "protocol_name": "",
        "subject_id": "P01",
        "session_id": "2020-01-01",
    }
    base.update(values)
    return base


def _one_thumbnail(*_: object) -> list[np.ndarray]:
    return [np.ones((8, 8), np.float32)]


@pytest.fixture(autouse=True)
def thumbnails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every series yields one small thumbnail (no files are read)."""
    monkeypatch.setattr(pixels, "series_thumbnails", _one_thumbnail)


def run(rows: list[dict[str, str]], answers: list[tuple[str, float, dict[str, float]]]) -> Any:
    """second_opinion with the stub model."""
    return second_opinion(rows, cast("RegionClassifier", StubModel(answers)))


def test_brain_mr_with_unknown_sequence_gets_a_hint_and_keeps_its_label() -> None:
    """Head by pixels, FLAIR above the threshold: a hint, the header stays unknown."""
    (out,) = run([row()], [("head", 0.95, probs("FLAIR", SURE))])
    assert out["status"] == "hint"
    assert out["pixel_sequence_hint"] == "FLAIR"
    assert out["header_sequence"] == "unknown"
    assert out["pixel_source"] == PIXEL_SOURCE == "pixels, unverified"
    assert hint_text(out).startswith("header: unknown; pixels suggest FLAIR (")
    assert hint_text(out).endswith("unverified")


def test_no_hint_below_the_threshold_or_for_other_looks() -> None:
    """Under the threshold, or a DWI look, is 'unsure': no sequence is named."""
    low, dwi = run(
        [row(), row(series_uid="2")],
        [("head", 0.95, probs("T1", UNSURE)), ("head", 0.95, probs("DWI", 0.99))],
    )
    assert (low["status"], low["pixel_sequence_hint"]) == ("unsure", "")
    assert (dwi["status"], dwi["pixel_sequence_hint"]) == ("unsure", "")


def test_sequence_hints_are_for_brain_mr_only() -> None:
    """A spine image gets no sequence hint, only its region."""
    (out,) = run([row()], [("spine", 0.97, probs("T2", 0.99))])
    assert out["status"] == "not_brain"
    assert out["pixel_sequence_hint"] == ""
    assert out["pixel_region"] == "spine"
    assert "pixels suggest spine" in hint_text(out)


def test_header_head_opens_the_sequence_hint_even_when_pixels_are_unsure() -> None:
    """BodyPartExamined BRAIN counts as brain even if the image model hesitates."""
    (out,) = run([row(body_part="BRAIN")], [("neck", 0.5, probs("T1", SURE))])
    assert out["status"] == "hint" and out["pixel_sequence_hint"] == "T1"
    assert out["header_region"] == "head"


def test_known_sequence_with_a_region_is_not_looked_at() -> None:
    """Nothing to add: a high-confidence label and a stated region."""
    known = row(sequence="T1", sequence_confidence="high", body_part="BRAIN")
    assert run([known], []) == []


def test_known_sequence_without_a_region_gets_a_region_only() -> None:
    """The sequence is known; only the missing body region is guessed."""
    known = row(sequence="T2", sequence_confidence="high")
    (out,) = run([known], [("head", 0.9, probs("T2", 0.99))])
    assert out["status"] == "region_only" and out["pixel_sequence_hint"] == ""
    assert out["pixel_region"] == "head"


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "d"
    write_series(root / "a", patient="P1", study_date="20200101", description="WIP 501")
    write_series(
        root / "b",
        patient="P1",
        study_date="20200101",
        description="T1 axial",
        BodyPartExamined="BRAIN",
    )
    out = tmp_path / "work"
    index_dataset(root, out)
    return out


def test_missing_extra_is_a_message_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without open_clip/torch the tool says so and writes nothing."""
    out = _dataset(tmp_path)
    monkeypatch.setattr(pixels, "pixels_unavailable", lambda: "the image model is not installed")
    result = pixel_second_opinion(out)
    assert not result["available"]
    assert "not installed" in result["summary"]
    assert not resolve_index_path(out).with_name(PIXEL_HINTS_FILENAME).exists()


def test_hints_reach_summarize_and_check_but_never_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool writes pixel_hints.csv; the index labels stay; other tools quote hints."""
    out = _dataset(tmp_path)
    before = load_index(resolve_index_path(out))
    monkeypatch.setattr(pixels, "pixels_unavailable", lambda: None)
    stub = StubModel([("head", 0.95, probs("FLAIR", SURE))] * 2)
    monkeypatch.setattr(pixels, "RegionClassifier", lambda: stub)
    result = pixel_second_opinion(out)
    assert result["available"] and result["n_sequence_hints"] == 1
    assert "pixels suggest FLAIR" in result["hints_table"]
    after = load_index(resolve_index_path(out))
    pd.testing.assert_frame_equal(before, after)
    assert "unknown" in set(after["sequence"])

    summary = summarize_dataset(out)
    assert summary["n_pixel_hints"] == 1
    assert "header: unknown; pixels suggest FLAIR" in summary["pixel_hints"][0]
    assert "PIXEL HINTS" in summary["_render"]

    findings = pd.read_csv(check_dataset(out)["discrepancies_path"], keep_default_na=False)
    hints = findings[findings["kind"] == "pixel_hint"]
    assert len(hints) == 1 and hints.iloc[0]["severity"] == "info"
    assert "unverified" in hints.iloc[0]["what"]


def test_index_dataset_offers_the_second_opinion_but_does_not_run_it(tmp_path: Path) -> None:
    """Off by default: the unknown series is offered a hint, the model is not loaded."""
    root = tmp_path / "d"
    write_series(root / "a", patient="P1", study_date="20200101", description="WIP 501")
    result = index_dataset(root, tmp_path / "work")
    assert result["pixel_hints_summary"] == ""
    assert "pixel_second_opinion" in result["_render"]


def test_a_missing_review_row_names_the_hinted_series_as_not_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No FLAIR by header; the unknown series with a FLAIR hint is named, row stays missing."""
    from medmcp_cohort.tools.dataset import select_series
    from medmcp_cohort.tools.review import review_selection

    out = _dataset(tmp_path)
    monkeypatch.setattr(pixels, "pixels_unavailable", lambda: None)
    stub = StubModel([("head", 0.95, probs("FLAIR", SURE))] * 2)
    monkeypatch.setattr(pixels, "RegionClassifier", lambda: stub)
    pixel_second_opinion(out)
    selection = select_series(out, {"sequence": ["T1"]}, output_dir=tmp_path / "sel")
    review = review_selection(Path(selection["selection_path"]), ["T1", "FLAIR"])
    assert review["counts"]["missing"] == 1
    record = pd.read_csv(review["review_csv_path"], keep_default_na=False)
    flair = record[record["role"] == "FLAIR"].iloc[0]
    assert flair["status"] == "missing"
    assert "not counted, 'WIP 501': header: unknown; pixels suggest FLAIR" in flair["reason"]
