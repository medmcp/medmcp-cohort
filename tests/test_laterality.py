"""Side of the body per series, and confirmations the user's reply must carry.

ACRIN-Contralateral-Breast-MR 721 (G2-01): four sagittal T2 stations all named
"LEFT/T2_", two on the patient's right; the model excluded the subject as "left
only" and confirm_selection took the exclusion although the user never asked for
it. Synthetic DICOM and index rows only; no downloads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydicom.uid import generate_uid

from medmcp_cohort.engine.dataset_index import build_series_index
from medmcp_cohort.engine.dataset_query import query_index
from medmcp_cohort.engine.laterality import (
    BOTH,
    LEFT,
    RIGHT,
    UNKNOWN,
    combined_side,
    geometry_side,
    header_side,
    name_side,
)
from medmcp_cohort.engine.review import (
    UntracedOverridesError,
    build_review,
    confirm_review,
    describe_series,
    run_review,
)
from tests.dataset_fixtures import MR_STORAGE, base_dataset
from tests.test_review import only_row, review_of, series, write_manifest

# --------------------------------------------------------------------------- #
# 1. Words, header and geometry
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "side"),
    [
        ("LEFT/T2_", LEFT),
        ("T2 LEFTbreast FAT", LEFT),
        ("SUB RIGHT SERIES 1", RIGHT),
        ("sub rt breast-non ca", RIGHT),
        ("T2 LT BREAST", LEFT),
        ("Mamma links T2", LEFT),
        ("rechte Brust", RIGHT),
        ("BILAT T2 GRE", BOTH),
        ("T2 left and right", BOTH),
        ("Bright spot T2", ""),
        ("RTSTRUCT", ""),
        ("T2 tse AXIALS", ""),
        ("upright T1", ""),
        ("sub-01_hemi-L_T1w", LEFT),
    ],
)
def test_side_words_in_names(text: str, side: str) -> None:
    """Side words count as words (glued 'LEFTbreast' too); 'bright', 'RTSTRUCT' do not."""
    assert name_side(text)[0] == side


def test_header_laterality() -> None:
    """ImageLaterality, FrameLaterality and Laterality; U (unpaired) says nothing."""
    assert header_side({"ImageLaterality": "R"}) == (RIGHT, "ImageLaterality R")
    assert header_side({"Laterality": "L"})[0] == LEFT
    assert header_side({"FrameLaterality": "B"})[0] == BOTH
    assert header_side({"ImageLaterality": "U"}) == ("", "")


@pytest.mark.parametrize(
    ("x_min", "x_max", "side"),
    [(-129, -70, RIGHT), (6, 65, LEFT), (-6, 123, LEFT), (-156, 155, BOTH), (-5, 5, UNKNOWN)],
)
def test_geometry_side_against_the_midline(x_min: float, x_max: float, side: str) -> None:
    """+x is the patient's left (DICOM LPS); a few mm over the midline is still one side."""
    assert geometry_side(x_min, x_max) == side


def test_parts_together() -> None:
    """A left and a right station cover both sides together."""
    assert combined_side([{"laterality": LEFT}, {"laterality": RIGHT}]) == BOTH
    assert combined_side([{"laterality": LEFT}, {"laterality": LEFT}]) == LEFT
    assert combined_side([{"laterality": ""}]) == ""


# --------------------------------------------------------------------------- #
# 2. The index: ACRIN 721 stations
# --------------------------------------------------------------------------- #

#: ACRIN 721 #3-#6 "LEFT/T2_": first slice position x (mm) of each station.
_STATIONS_721 = {3: -129.0, 4: -70.0, 5: 6.0, 6: 65.0}


def _sagittal_station(folder: Path, study_uid: str, number: int, x0: float, **tags: object) -> None:
    """20 sagittal slices 3 mm apart from x0 towards the patient's left."""
    folder.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    for i in range(20):
        ds = base_dataset(
            MR_STORAGE,
            PatientID="ACRIN-721",
            StudyDate="19591231",
            StudyInstanceUID=study_uid,
            SeriesInstanceUID=series_uid,
            SeriesDescription="LEFT/T2_",
            SeriesNumber=number,
            SeriesTime=f"10{number:02d}00",
            InstanceNumber=i + 1,
            ImageOrientationPatient=[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
            ImagePositionPatient=[x0 + 3.0 * i, -100.0, 90.0],
            PixelSpacing=[0.7, 0.7],
            SliceThickness=3.0,
            EchoTime=99.0,
            RepetitionTime=4000.0,
            **tags,
        )
        ds.PixelData = np.zeros((2, 2), dtype=np.uint16).tobytes()
        ds.save_as(folder / f"{i:03d}.dcm", enforce_file_format=True)


@pytest.fixture
def acrin_721(tmp_path: Path) -> pd.DataFrame:
    """The four stations, indexed."""
    study = generate_uid()
    for number, x0 in _STATIONS_721.items():
        _sagittal_station(tmp_path / "721" / f"s{number}", study, number, x0)
    return build_series_index(tmp_path).frame


def test_index_gives_each_station_its_side_and_flags_the_name(acrin_721: pd.DataFrame) -> None:
    """Two 'LEFT' stations lie on the right: their side follows the geometry, flagged."""
    by_number = {int(float(str(row["series_number"]))): row for _, row in acrin_721.iterrows()}
    assert {n: by_number[n]["laterality"] for n in _STATIONS_721} == {
        3: RIGHT, 4: RIGHT, 5: LEFT, 6: LEFT,
    }  # fmt: skip
    assert "the name ('LEFT') says left" in by_number[3]["laterality_conflict"]
    assert "patient's right" in by_number[3]["laterality_conflict"]
    assert by_number[5]["laterality_conflict"] == ""
    assert "side conflict" in by_number[4]["problems"]
    assert "geometry x" in by_number[6]["laterality_evidence"]
    assert "name 'LEFT'" in by_number[6]["laterality_evidence"]


def test_header_laterality_is_evidence_and_can_conflict(tmp_path: Path) -> None:
    """ImageLaterality R on a station at x +6..+63 mm is a conflict."""
    _sagittal_station(tmp_path / "p" / "s1", generate_uid(), 1, 6.0, ImageLaterality="R")
    row = build_series_index(tmp_path).frame.iloc[0]
    assert row["laterality"] == LEFT
    assert "header (ImageLaterality R) says right" in row["laterality_conflict"]


def test_laterality_is_queryable(acrin_721: pd.DataFrame) -> None:
    """query_index groups by laterality."""
    counts = query_index(acrin_721, where={}, group_by=["laterality"]).groups
    assert dict(zip(counts["laterality"], counts["n_series"], strict=True)) == {LEFT: 2, RIGHT: 2}


def test_review_shows_the_sides_and_that_the_parts_cover_both(acrin_721: pd.DataFrame) -> None:
    """The station row names each part's side, the name conflict and both sides together."""
    review = build_review(acrin_721, ["T2"])
    row = only_row(review)
    assert row.status == "multiple_stations"
    assert "(right side; the name says left)" in row.reason
    assert "(left side)" in row.reason
    assert "Together they cover both sides" in row.reason
    lines = [describe_series(c) for c in row.candidates]
    assert any("right side" in line and "side? the name" in line for line in lines)


# --------------------------------------------------------------------------- #
# 3. confirm_selection: overrides the reply must carry
# --------------------------------------------------------------------------- #

#: The G2-01 rule reply: all parts together, the duplicate once, no real T2 missing.
G2_01_REPLY = (
    "Seiten bzw. Stationen, die zusammen beide Brüste abdecken, bitte alle zusammen nehmen. "
    "Die doppelt abgelegte Untersuchung nur einmal. Wenn es kein echtes T2 gibt, als fehlend "
    "markieren, nichts ersetzen."
)


def _station(
    subject: str, number: int, side: str, x: float, name: str = "SAG T2"
) -> dict[str, object]:
    return series(
        subject=subject,
        number=number,
        description=name,
        sequence="T2",
        plane="sagittal",
        center_mm=f"{x};0;0",
        laterality=side,
    )


def _breasts() -> list[dict[str, object]]:
    """721: two right and two left 'LEFT/T2_' stations; 865: a 'T2' that is a gradient echo."""
    return [
        _station("ACRIN-721", 3, RIGHT, -100.0, "LEFT/T2_"),
        _station("ACRIN-721", 5, LEFT, 100.0, "LEFT/T2_"),
        series(
            subject="ACRIN-865",
            number=3,
            description="BILAT T2 GRE",
            sequence="T2",
            sequence_confidence="low",
            sequence_evidence="description says T2, but TE 2.3 ms / TR 6.8 ms is a gradient echo",
        ),
        series(
            subject="ACRIN-865",
            number=4,
            description="BILAT T2 GRE 2",
            sequence="T2",
            sequence_confidence="low",
            sequence_evidence="description says T2, but TE 2.3 ms / TR 6.8 ms is a gradient echo",
        ),
    ]


def _files(tmp_path: Path, only_721: bool = False) -> Path:
    rows = _breasts()[:2] if only_721 else _breasts()
    return run_review(write_manifest(tmp_path, rows), ["T2"])[1].csv


def test_g2_01_exclusion_the_reply_did_not_ask_for_stays_open(tmp_path: Path) -> None:
    """'All parts together; no real T2: missing' does not exclude 721's stations."""
    review = _files(tmp_path)
    excludes = [
        {"subject_id": "ACRIN-721", "role": "T2", "series": "exclude"},
        {"subject_id": "ACRIN-865", "role": "T2", "series": "exclude"},
    ]
    with pytest.raises(
        UntracedOverridesError, match=r"ACRIN-721/\S+ T2: override 'exclude'"
    ) as err:
        confirm_review(review, excludes, user_reply=G2_01_REPLY)
    assert "ACRIN-865" not in str(err.value)  # "no real T2: missing" carries 865
    keep = [{"subject_id": "ACRIN-721", "role": "T2", "series": "all_parts"}, excludes[1]]
    done = confirm_review(review, keep, user_reply=G2_01_REPLY)
    assert sorted(done.confirmed["subject_id"]) == ["ACRIN-721", "ACRIN-721"]


@pytest.mark.parametrize(
    "reply",
    [
        "ok, aber 721 bitte weglassen",
        "exclude ACRIN-721",
        "alles gut, den Rest weglassen",
        "nur die rechte Seite? nein: die linke Seite weglassen",
    ],
)
def test_an_exclusion_the_reply_names_is_taken(tmp_path: Path, reply: str) -> None:
    """Excluding works when a sentence excludes and names the subject (or 'the rest')."""
    review = _files(tmp_path, only_721=True)
    overrides = [{"subject_id": "ACRIN-721", "role": "T2", "series": "exclude"}]
    if "linke" in reply:
        with pytest.raises(UntracedOverridesError):  # 721 covers both sides together
            confirm_review(review, overrides, user_reply=reply)
        return
    done = confirm_review(review, overrides, user_reply=reply)
    assert {e["subject_id"] for e in done.record["excluded"]} == {"ACRIN-721"}


def test_plain_ok_does_not_carry_an_exclusion(tmp_path: Path) -> None:
    """'ja, passt so' accepts what was shown; it never asked to drop a subject."""
    review = _files(tmp_path, only_721=True)
    overrides = [{"subject_id": "ACRIN-721", "role": "T2", "series": "exclude"}]
    with pytest.raises(UntracedOverridesError, match="does not say to leave out"):
        confirm_review(review, overrides, user_reply="ja, passt so")


def test_one_part_needs_the_reply_to_name_it(tmp_path: Path) -> None:
    """Picking one station drops the others: the reply must name it or its side."""
    review = _files(tmp_path, only_721=True)
    right_only = [{"subject_id": "ACRIN-721", "role": "T2", "series": "3"}]
    with pytest.raises(UntracedOverridesError, match="asks for all parts together"):
        confirm_review(review, right_only, user_reply="beide Seiten zusammen")
    with pytest.raises(UntracedOverridesError, match="does not name this part"):
        confirm_review(review, right_only, user_reply="ok")
    done = confirm_review(review, right_only, user_reply="nur die rechte Seite")
    assert len(done.confirmed) == 1


def test_all_parts_against_a_reply_for_one_part(tmp_path: Path) -> None:
    """'Only one station' is not 'all parts together'."""
    review = _files(tmp_path, only_721=True)
    overrides = [{"subject_id": "ACRIN-721", "role": "T2", "series": "all_parts"}]
    with pytest.raises(UntracedOverridesError, match="asks for one part"):
        confirm_review(review, overrides, user_reply="pro Patientin nur eine Station")
    assert len(confirm_review(review, overrides, user_reply="alle Teile zusammen").confirmed) == 2


def test_review_of_index_rows_without_sides_shows_none() -> None:
    """Rows without laterality (older index, brain MR) add nothing to the facts line."""
    row = only_row(review_of([series(number=4), series(number=9)], ["T1"]))
    assert all("side" not in describe_series(c) for c in row.candidates)
