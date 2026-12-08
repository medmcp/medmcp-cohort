"""Review and confirm a series selection: rules, statuses, overrides, provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from medmcp_cohort.engine.dataset_index import INDEX_COLUMNS, parse_time
from medmcp_cohort.engine.dataset_query import load_index
from medmcp_cohort.engine.drafts import DraftSelectionError
from medmcp_cohort.engine.flow import build_flow
from medmcp_cohort.engine.review import (
    UnresolvedRowsError,
    build_review,
    check_review_age,
    check_user_reply,
    confirm_review,
    kernel_class,
    parse_roles,
    run_review,
)
from medmcp_cohort.tools.dataset import select_series
from medmcp_cohort.tools.review import confirm_selection, review_selection

_counter = iter(range(1, 10_000))


def series(
    subject: str = "P01",
    session: str = "2020-01-01",
    number: int | None = 1,
    description: str = "T1",
    **values: object,
) -> dict[str, object]:
    """One index row with sensible defaults (a 2D axial T1, 1 x 1 x 3 mm, 30 slices)."""
    uid = next(_counter)
    row: dict[str, object] = dict.fromkeys(INDEX_COLUMNS, "")
    row.update(
        dataset="synthetic",
        subject_id=subject,
        session_id=session,
        session_index=1,
        series_uid=f"1.2.3.{uid}",
        series_number="" if number is None else float(number),
        path=f"/data/{subject}/{session}/s{uid}",
        input_kind="dicom",
        modality="MR",
        series_description=description,
        sequence="T1",
        sequence_confidence="high",
        contrast="no",
        plane="axial",
        is_3d=False,
        voxel_x_mm=1.0,
        voxel_y_mm=1.0,
        voxel_z_mm=3.0,
        slice_thickness_mm=3.0,
        n_slices=30,
        matrix="256x256",
        is_localizer=False,
        is_derived=False,
        object_kind="image",
        acquisition_time="",
        center_mm="0;0;0",
    )
    row.update(values)
    return row


def write_manifest(
    folder: Path, rows: list[dict[str, object]], criteria: dict[str, Any] | None = None
) -> Path:
    """Write a select_series-shaped manifest (and its criteria file)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sel_series.csv"
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(path, index=False)
    (folder / "sel_criteria.json").write_text(
        json.dumps({"criteria": criteria or {}, "flow": []}), encoding="utf-8"
    )
    return path


def review_of(rows: list[dict[str, object]], roles: list[Any], **kwargs: Any) -> Any:
    """Build a review from index rows.

    A ``prefer`` here stands for a rule the user stated, so it carries user
    words unless the test passes ``user_words`` itself (``""``: none).
    """
    if kwargs.get("prefer") and "user_words" not in kwargs:
        kwargs["user_words"] = "take the better one by that rule"
    frame = pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS))
    return build_review(frame.astype(str).replace("nan", ""), roles, **kwargs)


def only_row(review: Any, role: str | None = None) -> Any:
    """The single review row (of one role)."""
    rows = [r for r in review.rows if role is None or r.role == role]
    assert len(rows) == 1
    return rows[0]


# --------------------------------------------------------------------------- #
# Roles
# --------------------------------------------------------------------------- #


def test_roles_bare_sequence_next_to_contrast_means_the_other_state() -> None:
    """Roles bare sequence next to contrast means the other state."""
    roles = parse_roles(["T1", "T1+contrast", "FLAIR", "T2@sagittal"])
    assert [r.label for r in roles] == ["T1-contrast", "T1+contrast", "FLAIR", "T2@sagittal"]
    assert "read as T1-contrast" in roles[0].note


@pytest.mark.parametrize(
    "roles",
    [["T2", "T2@axial"], ["T1", "T1"], ["T1", "T1+contrast", "T1-contrast"], ["T9"], ["T2@up"]],
)
def test_roles_that_overlap_or_do_not_exist_are_refused(roles: list[str]) -> None:
    """Roles that overlap or do not exist are refused."""
    with pytest.raises(ValueError, match=r"overlap|duplicate|unknown"):
        parse_roles(roles)


# --------------------------------------------------------------------------- #
# Each rule
# --------------------------------------------------------------------------- #


def test_plain_t1_role_does_not_take_a_contrast_enhanced_series() -> None:
    """A bare 'T1' takes the native T1 over a contrast-enhanced one, without a question."""
    review = review_of(
        [
            series(number=1, description="T1W", contrast="unknown"),
            series(number=2, description="T1WKS", contrast="yes"),
            series(number=3, description="FLAIR", sequence="FLAIR"),
        ],
        ["T1", "FLAIR"],
    )
    row = only_row(review, "T1")
    assert row.status == "ok"
    assert row.chosen["description"] == "T1W"
    assert "unenhanced_for_plain_role" in row.reason
    assert "contrast-enhanced" in row.reason


def test_plain_t1_role_with_only_enhanced_series_asks() -> None:
    """Only a contrast-enhanced T1 for a bare 'T1' is a question, not a silent pick."""
    review = review_of([series(description="T1 KM", contrast="yes")], ["T1"])
    row = only_row(review)
    assert row.status == "needs_decision"
    assert row.chosen is None
    assert "T1+contrast" in row.reason


def test_plain_flair_role_ignores_an_inherited_contrast_flag() -> None:
    """A FLAIR whose header carries the study's contrast agent stays a FLAIR candidate.

    A processed FLAIR (derived) with ContrastBolusAgent from the study is still
    only_derived, as in rules v5, not a question about contrast.
    """
    review = review_of(
        [
            series(number=1, description="T1", contrast="no"),
            series(
                number=2,
                description="t2_Flair_axial: Processed",
                sequence="FLAIR",
                contrast="yes",
                is_derived=True,
            ),
        ],
        ["T1", "FLAIR"],
    )
    row = only_row(review, "FLAIR")
    assert row.status == "only_derived"
    assert "unenhanced_for_plain_role" not in row.reason
    t2 = review_of(
        [
            series(number=1, description="T2", sequence="T2", contrast="no"),
            series(number=2, description="T2 post", sequence="T2", contrast="yes"),
        ],
        ["T2"],
    )
    assert "unenhanced_for_plain_role" not in only_row(t2).reason


def test_contrast_roles_and_ct_keep_their_candidates() -> None:
    """'T1+contrast' still takes the enhanced T1; a bare 'CT' still takes a contrast CT."""
    rows = [
        series(number=1, description="T1", contrast="no"),
        series(number=2, description="T1 KM", contrast="yes"),
    ]
    review = review_of(rows, ["T1+contrast"])
    assert only_row(review).chosen["description"] == "T1 KM"
    ct = review_of(
        [series(description="venous", modality="CT", sequence="CT", contrast="yes")], ["CT"]
    )
    assert only_row(ct).status == "ok"


def test_derived_and_localizers_are_dropped_first() -> None:
    """Derived and localizers are dropped first."""
    review = review_of(
        [
            series(number=2, description="T1 AX"),
            series(number=9, description="T1 MPR COR", is_derived=True),
            series(number=10, description="T1 loc", is_localizer=True),
        ],
        ["T1"],
    )
    row = only_row(review)
    assert row.status == "ok"
    assert row.chosen["description"] == "T1 AX"
    assert "drop_localizers_derived" in row.reason


def test_only_derived_candidates_are_kept_and_flagged() -> None:
    """UPenn-GBM: every T1 is a CaPTk-processed copy; never 'missing'."""
    review = review_of(
        [
            series(description="t1 axial: Processed_CaPTk", is_derived=True),
            series(description="AIMI loc", number=3, is_localizer=True),
        ],
        ["T1"],
    )
    row = only_row(review)
    assert row.status == "only_derived"
    assert row.only_derived
    assert row.chosen["description"] == "t1 axial: Processed_CaPTk"


def test_a_lone_localizer_is_missing() -> None:
    """A lone localizer is missing."""
    row = only_row(review_of([series(description="T1 survey", is_localizer=True)], ["T1"]))
    assert row.status == "missing"


def test_requested_plane_prefers_the_first_listed_plane() -> None:
    """Requested plane prefers the first listed plane."""
    rows = [
        series(number=5, plane="axial", description="T1 AX"),
        series(number=3, plane="coronal", description="T1 COR"),
    ]
    row = only_row(review_of(rows, ["T1"], criteria={"plane": ["coronal", "axial"]}))
    assert row.chosen["description"] == "T1 COR"
    assert "requested_plane" in row.reason


def test_3d_beats_2d_and_isotropic_spacing_counts_as_3d() -> None:
    """3d beats 2d and isotropic spacing counts as 3d."""
    rows = [
        series(number=8, description="T1 SE"),
        series(number=2, description="T1 MPRAGE", is_3d=True, slice_thickness_mm=1.0),
    ]
    asked = only_row(review_of(rows, ["T1"]))
    assert asked.status == "needs_decision"
    assert asked.chosen is None
    assert asked.suggested["description"] == "T1 MPRAGE"
    assert "prefer_3d" in asked.suggestion
    assert only_row(review_of(rows, ["T1"], prefer=["prefer_3d"])).chosen["description"] == (
        "T1 MPRAGE"
    )
    spacing_only = [
        series(number=8, description="T1 SE"),
        series(
            number=2,
            description="T1 iso",
            is_3d="",
            voxel_z_mm=1.0,
            slice_thickness_mm=1.0,
            n_slices=176,
        ),
    ]
    row = only_row(review_of(spacing_only, ["T1"], prefer=["prefer_3d"]))
    assert row.chosen["description"] == "T1 iso"
    assert row.chosen["dimension_source"] == "voxel spacing"


def test_thinnest_slices_then_inplane_resolution_then_latest_series() -> None:
    """Thinnest slices then inplane resolution then latest series."""
    thin = [
        series(number=9, description="T1 5mm", slice_thickness_mm=5.0, voxel_z_mm=5.0),
        series(number=4, description="T1 3mm", n_slices=50),  # same 150 mm coverage
    ]
    assert only_row(review_of(thin, ["T1"], prefer=["thinnest_slices"])).chosen["description"] == (
        "T1 3mm"
    )
    fine = [
        series(number=9, description="coarse"),
        series(number=4, description="fine", voxel_x_mm=0.5, voxel_y_mm=0.5),
    ]
    row = only_row(
        review_of(fine, ["T1"], prefer=["thinnest_slices", "highest_inplane_resolution"])
    )
    assert row.chosen["description"] == "fine"
    assert "highest_inplane_resolution" in row.reason
    latest = [series(number=4, description="first"), series(number=9, description="repeat")]
    row = only_row(review_of(latest, ["T1"], prefer=["latest_series"]))
    assert row.chosen["description"] == "repeat"
    assert "latest_series" in row.reason
    assert "(prefer=['latest_series'])" in row.reason
    earliest = only_row(review_of(latest, ["T1"], prefer=["earliest_series"]))
    assert earliest.chosen["description"] == "first"


def test_latest_series_falls_back_to_acquisition_time() -> None:
    """Latest series falls back to acquisition time."""
    rows = [
        series(number=None, description="a", acquisition_time="10:00:00"),
        series(number=None, description="b", acquisition_time="10:20:00"),
    ]
    row = only_row(review_of(rows, ["T1"], prefer=["latest_series"]))
    assert row.chosen["description"] == "b"
    assert "acquired 10:20:00" in row.reason


def test_partial_coverage_loses_before_thin_slices() -> None:
    """cmb-mml 'Ax T2 add' (10 slices) and needle-check CT must not beat a full scan."""
    rows = [
        series(number=3, description="Ax T2 FRFSE", n_slices=25, sequence="T2"),
        series(
            number=7,
            description="Ax T2 add",
            n_slices=10,
            sequence="T2",
            slice_thickness_mm=2.0,
            voxel_z_mm=2.0,
        ),
    ]
    asked = only_row(review_of(rows, ["T2"]))
    assert asked.status == "needs_decision"
    assert asked.suggested["description"] == "Ax T2 FRFSE"
    row = only_row(review_of(rows, ["T2"], prefer=["full_coverage", "thinnest_slices"]))
    assert row.chosen["description"] == "Ax T2 FRFSE"
    assert "full_coverage" in row.reason
    assert "partial coverage" in row.reason


def test_needle_check_passes_lose_on_their_short_extent() -> None:
    """cmb-aml: 21 images over 3 positions (15 mm) is not a full 20-slice scan."""
    rows = [
        series(number=2, description="Pre Procedure", n_slices=20, extent_mm=100.0),
        series(number=3, description="", n_slices=21, voxel_z_mm=2.5, extent_mm=15.0),
    ]
    row = only_row(review_of(rows, ["T1"], prefer=["full_coverage"]))
    assert row.chosen["description"] == "Pre Procedure"
    assert "full_coverage" in row.reason


def test_a_pick_between_half_and_most_coverage_needs_a_decision() -> None:
    """A pick covering 50-80 % of the largest candidate is not taken by the rules (U4)."""
    rows = [
        series(number=3, description="multi-slab", n_slices=100, voxel_z_mm=0.7),
        series(
            number=6,
            description="high-res",
            n_slices=80,
            voxel_z_mm=0.5,
            slice_thickness_mm=0.5,
        ),
    ]
    row = only_row(review_of(rows, ["T1"], prefer=["full_coverage", "thinnest_slices"]))
    assert row.status == "needs_decision"
    assert row.chosen is None
    assert len(row.tied) == 2
    assert "partial coverage?" in row.reason
    assert "57%" in row.reason


def test_different_stations_are_multiple_stations_not_a_pick() -> None:
    """C-, T- and L-spine sagittal T2 of one visit are not alternatives."""
    rows = [
        series(number=n, description=d, sequence="T2", plane="sagittal", center_mm=c)
        for n, d, c in (
            (6, "Csp Sag T2", "0;-95;0"),
            (11, "Tsp Sag T2", "4;-107;-260"),
            (16, "Sag T2", "4;-74;-500"),
        )
    ]
    row = only_row(review_of(rows, ["T2"]))
    assert row.status == "multiple_stations"
    assert row.chosen is None
    assert len(row.tied) == 3
    assert "same_station" in row.reason


def test_overlapping_series_are_one_station() -> None:
    """Overlapping series are one station."""
    rows = [
        series(number=3, description="T2 a", sequence="T2", center_mm="0;0;0"),
        series(number=4, description="T2 b", sequence="T2", center_mm="0;0;10"),
    ]
    row = only_row(review_of(rows, ["T2"]))
    assert row.status == "needs_decision"  # alternatives of one part: the person decides
    assert "same_station" not in row.reason
    assert row.candidates[0]["siblings"][0]["overlap"] == 0.89


def test_identical_copies_count_once() -> None:
    """The same acquisition stored twice (other UID, other description) is not a tie."""
    copy = {"acquisition_time": "18:16:40", "sequence": "T2", "plane": "sagittal"}
    rows = [
        series(number=5, description="QS - Sag T2 FSE L-Spine", **copy),
        series(number=5, description="Sag T2 FSE L-Spine>", **copy),
    ]
    row = only_row(review_of(rows, ["T2"]))
    assert row.status == "ok"
    assert "identical copies" in row.reason
    assert row.chosen["description"] == "QS - Sag T2 FSE L-Spine"


def test_identical_rows_without_a_time_are_a_tie() -> None:
    """Identical rows without a time are a tie."""
    rows = [series(number=2, description="T1"), series(number=2, description="T1")]
    row = only_row(review_of(rows, ["T1"]))
    assert row.status == "needs_decision"
    assert "no acquisition time to tell a repeat" in row.reason
    assert len(row.tied) == 2


def test_contrast_uncertainty_is_a_tie() -> None:
    """Contrast uncertainty is a tie."""
    rows = [
        series(number=7, description="T1 post", contrast="yes"),
        series(number=7, description="T1 post", contrast="unknown"),
    ]
    row = only_row(review_of(rows, ["T1+contrast"]))
    assert row.status == "needs_decision"
    assert "differ only in contrast certainty" in row.reason


def test_unknown_contrast_pick_needs_a_decision_unless_its_partner_is_certain() -> None:
    """Unknown contrast pick needs a decision unless its partner is certain."""
    alone = only_row(review_of([series(description="T1 3D", contrast="unknown")], ["T1+contrast"]))
    assert alone.status == "needs_decision"
    assert "contrast is unknown" in alone.reason
    pair_rows = [
        series(number=3, description="t1 axial", contrast="unknown"),
        series(number=7, description="t1 axial stealth-post", contrast="yes"),
    ]
    pair = review_of(pair_rows, ["T1", "T1+contrast"])
    # Without a preference the post-contrast row is a decision (an unknown-contrast T1
    # is a candidate too), so the unknown T1 cannot be read as native either.
    post = only_row(pair, "T1+contrast")
    assert post.status == "needs_decision"
    assert post.suggested["description"] == "t1 axial stealth-post"
    assert only_row(pair, "T1-contrast").suggested["description"] == "t1 axial"
    decided = review_of(pair_rows, ["T1", "T1+contrast"], prefer=["latest_series"])
    native = only_row(decided, "T1-contrast")
    assert native.status == "ok"
    assert native.chosen["description"] == "t1 axial"
    assert "read as T1-contrast" in native.reason
    assert only_row(decided, "T1+contrast").chosen["description"] == "t1 axial stealth-post"


def test_complementary_phase_encoding_pairs_are_flagged() -> None:
    """Complementary phase encoding pairs are flagged."""
    rows = [
        series(number=n, description=d, sequence="DWI")
        for n, d in ((4, "dti_tra_dir16_PA"), (5, "dti_tra_dir16_AP"))
    ]
    row = only_row(review_of(rows, ["DWI"]))
    assert row.status == "needs_decision"
    assert "complementary_pair?" in row.reason


def test_file_name_contradicting_the_header_needs_a_decision() -> None:
    """ds005096: an acq-MRV file whose sidecar says 3DTOF."""
    row = only_row(
        review_of(
            [
                series(
                    description="3DTOF 3 SLAB HR",
                    sequence="angio",
                    input_kind="bids",
                    path="/bids/sub-004/ses-1/anat/sub-004_ses-1_acq-MRV_angio.nii.gz",
                )
            ],
            ["angio"],
        )
    )
    assert row.status == "needs_decision"
    assert "venous" in row.reason and "tof" in row.reason


def test_custom_rule_order_and_unknown_rule() -> None:
    """Custom rule order and unknown rule."""
    rows = [
        series(number=9, description="2D late"),
        series(number=2, description="3D early", is_3d=True),
    ]
    row = only_row(review_of(rows, ["T1"], prefer=["latest_series"]))
    assert row.chosen["description"] == "2D late"
    # Naming an automatic rule is allowed and changes nothing.
    named = review_of(rows, ["T1"], prefer=["drop_localizers_derived", "most_slices"])
    assert only_row(named).status == "needs_decision"
    with pytest.raises(ValueError, match="unknown rule"):
        review_of(rows, ["T1"], prefer=["newest"])


def test_missing_role_and_one_series_per_role() -> None:
    """Missing role and one series per role."""
    review = review_of([series(description="FLAIR", sequence="FLAIR")], ["T1", "FLAIR"])
    assert only_row(review, "T1").status == "missing"
    assert only_row(review, "FLAIR").status == "ok"


# --------------------------------------------------------------------------- #
# Files, confirmation and the core's role logic
# --------------------------------------------------------------------------- #

_CORE_ROLE = re.compile(r"^(?P<seq>[^@+?-]+?)(?:(?P<mark>[+?-])contrast)?(?:@(?P<plane>\w+))?$")


def core_runs(path: Path, role_map: dict[str, str]) -> tuple[list[dict[str, str]], list[str]]:
    """A minimal copy of the core's ``runs_from_selection`` for a multi-input recipe.

    Groups rows by (collection, subject, session); every role must match exactly
    one row (sequence, then contrast and plane when the role names them), else
    the unit is skipped as missing or ambiguous.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [{k: v or "" for k, v in row.items()} for row in csv.DictReader(handle)]
    assert rows and "path" in rows[0] and "subject_id" in rows[0]
    assert "status" not in rows[0]  # the core would skip rows whose status is not ok

    def matches(role: str, row: dict[str, str]) -> bool:
        found = _CORE_ROLE.match(role)
        assert found is not None
        contrast = {"+": "yes", "-": "no", "?": "unknown"}.get(found.group("mark") or "", "")
        plane = (found.group("plane") or "").lower()
        return (
            row["sequence"].lower() == found.group("seq").lower()
            and (not contrast or row["contrast"].lower() == contrast)
            and (not plane or row["plane"].lower() == plane)
        )

    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["collection"], row["subject_id"], row["session_id"]), []).append(row)
    runs: list[dict[str, str]] = []
    skipped: list[str] = []
    for unit, members in groups.items():
        run: dict[str, str] = {}
        for name, role in role_map.items():
            hits = [m for m in members if matches(role, m)]
            if len(hits) != 1:
                skipped.append(f"{unit}: {len(hits)} x {role}")
                break
            run[name] = hits[0]["path"]
        else:
            runs.append(run)
    return runs, skipped


def _cohort(folder: Path) -> Path:
    rows = [
        # P01: two T1 (repeat), one T1+contrast, one FLAIR -> ok by latest series.
        series("P01", number=3, description="T1 SE", contrast="unknown"),
        series("P01", number=8, description="T1 SE repeat", contrast="unknown"),
        series("P01", number=12, description="T1 post", contrast="yes"),
        series("P01", number=5, description="FLAIR", sequence="FLAIR", contrast="unknown"),
        # P02: a T1 tie (identical, no time) -> needs_decision.
        series("P02", number=2, description="T1", contrast="no"),
        series("P02", number=2, description="T1", contrast="no"),
        series("P02", number=12, description="T1 post", contrast="yes"),
        series("P02", number=5, description="FLAIR", sequence="FLAIR"),
        # P03: no FLAIR -> missing.
        series("P03", number=3, description="T1", contrast="no"),
        series("P03", number=12, description="T1 post", contrast="yes"),
        # P04: a FLAIR labelled 'unknown' sequence, picked by override.
        series("P04", number=3, description="T1", contrast="no"),
        series("P04", number=12, description="T1 post", contrast="yes"),
        series("P04", number=6, description="dark fluid", sequence="unknown"),
    ]
    return write_manifest(folder, rows)


def test_review_writes_csv_html_and_record(tmp_path: Path) -> None:
    """Review writes csv html and record."""
    manifest = _cohort(tmp_path)
    review, files, record = run_review(manifest, ["T1", "T1+contrast", "FLAIR"])
    assert files.csv.name == "sel_review_DRAFT.csv"
    assert files.record.name == "sel_review_DRAFT.json"
    page = files.html.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert "DRAFT - NOT CONFIRMED" in page
    assert record["draft"] is True and record["confirmed"] is False
    assert record["manifest"]["sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert record["rule_order"][:2] == ["unenhanced_for_plain_role", "drop_localizers_derived"]
    counts = review.counts()
    assert counts == {
        "ok": 7,
        "only_derived": 0,
        "needs_decision": 3,
        "multiple_stations": 0,
        "missing": 2,
    }
    table = pd.read_csv(files.csv, dtype=str, keep_default_na=False)
    assert len(table) == 12
    assert set(table["draft_status"]) == {
        "DRAFT - not confirmed; confirm_selection writes the final list"
    }
    p01 = table[(table["subject_id"] == "P01") & (table["role"] == "T1-contrast")].iloc[0]
    assert p01["status"] == "needs_decision"
    assert p01["chosen_description"] == ""
    assert p01["suggested_series_number"] == "8"
    assert "latest_series" in p01["suggestion"]
    assert "30 slices" in p01["candidates"] and "T1 SE" in p01["alternatives"]


def test_rows_needing_action_come_first_and_paths_are_shortened(tmp_path: Path) -> None:
    """CSV and HTML list needs_decision, multiple_stations, only_derived, missing, ok."""
    rows = [
        series("P01", number=3, description="T1 ok"),
        series("P02", number=3, description="T1 copy"),
        series("P02", number=3, description="T1 copy"),
        series("P03", number=3, description="T1 MPR", is_derived=True),
        series("P04", number=3, description="Csp", center_mm="0;0;0"),
        series("P04", number=4, description="Tsp", center_mm="0;0;-300"),
        series("P05", number=3, description="FLAIR", sequence="FLAIR"),
    ]
    _, files, _ = run_review(write_manifest(tmp_path, rows), ["T1"])
    statuses = pd.read_csv(files.csv, dtype=str)["status"].tolist()
    assert statuses == ["needs_decision", "multiple_stations", "only_derived", "missing", "ok"]
    page = files.html.read_text(encoding="utf-8")
    shown = re.findall(r'<tr data-status="(\w+)"', page)
    assert shown == statuses
    full = rows[0]["path"]
    assert f"title='{full}'" in page
    assert f">…/{'/'.join(str(full).split('/')[-2:])}</div>" in page


def test_confirm_refuses_open_decisions_then_writes_core_shaped_manifest(tmp_path: Path) -> None:
    """Confirm refuses open decisions then writes core shaped manifest."""
    manifest = _cohort(tmp_path)
    _, files, _ = run_review(manifest, ["T1", "T1+contrast", "FLAIR"])
    with pytest.raises(UnresolvedRowsError, match="P02") as refused:
        confirm_review(files.csv)
    assert len(refused.value.rows) == 3
    assert not (tmp_path / "sel_confirmed.csv").exists()

    p02 = [
        r for r in pd.read_csv(manifest, dtype=str).to_dict("records") if r["subject_id"] == "P02"
    ]
    overrides: list[dict[str, object]] = [
        {"subject_id": "P02", "session_id": "2020-01-01", "role": "T1", "series": p02[1]["path"]},
        {"subject_id": "P03", "role": "FLAIR", "series": "exclude"},
        {"subject_id": "P04", "role": "FLAIR", "series": "6"},
        {"subject_id": "P01", "role": "T1", "series": "suggested"},
        {"subject_id": "P01", "role": "T1+contrast", "series": "suggested"},
    ]
    confirmation = confirm_review(files.csv, overrides, note="checked by JM")
    record = confirmation.record
    assert record["counts"]["subject_sessions_confirmed"] == 3
    assert record["counts"]["series_confirmed"] == 9
    assert [e["subject_id"] for e in record["excluded"]] == ["P03"]
    assert record["excluded"][0]["source"] == "override"
    assert (
        record["confirmed_csv"]["sha256"]
        == hashlib.sha256(confirmation.csv.read_bytes()).hexdigest()
    )
    assert record["manifest"]["sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert record["note"] == "checked by JM"
    assert all(o["applied_at"] for o in record["overrides"])
    assert record["counts"]["decided_by"]["suggestion accepted"] == 2
    assert record["rule_version"] and record["rule_order"]

    runs, skipped = core_runs(
        confirmation.csv, {"in_1": "T1-contrast", "in_2": "T1+contrast", "in_3": "FLAIR"}
    )
    assert skipped == []
    assert len(runs) == 3
    confirmed = pd.read_csv(confirmation.csv, dtype=str, keep_default_na=False)
    p04 = confirmed[(confirmed["subject_id"] == "P04") & (confirmed["role"] == "FLAIR")].iloc[0]
    assert (p04["sequence"], p04["index_sequence"], p04["decided_by"]) == (
        "FLAIR",
        "unknown",
        "override",
    )
    p01 = confirmed[(confirmed["subject_id"] == "P01") & (confirmed["role"] == "T1-contrast")]
    assert p01.iloc[0]["contrast"] == "no"
    assert p01.iloc[0]["index_contrast"] == "unknown"
    assert list(confirmed.columns[: len(INDEX_COLUMNS)]) == list(INDEX_COLUMNS)


def test_confirm_rejects_edited_review_and_changed_manifest(tmp_path: Path) -> None:
    """Confirm rejects edited review and changed manifest."""
    manifest = _cohort(tmp_path)
    _, files, _ = run_review(manifest, ["T1+contrast"])
    files.csv.write_text(files.csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="edited by hand"):
        confirm_review(files.csv)
    _, files, _ = run_review(manifest, ["T1+contrast"])
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed since the review"):
        confirm_review(files.csv)


def test_overrides_must_name_one_series_of_the_session(tmp_path: Path) -> None:
    """Overrides must name one series of the session."""
    manifest = _cohort(tmp_path)
    _, files, _ = run_review(manifest, ["T1"])
    resolve = {"subject_id": "P02", "role": "T1", "series": "2"}  # series number 2 twice
    with pytest.raises(ValueError, match="matches 2 series"):
        confirm_review(files.csv, [resolve])
    with pytest.raises(ValueError, match="matches no review row"):
        confirm_review(files.csv, [{"subject_id": "P99", "role": "T1", "series": "2"}])
    with pytest.raises(ValueError, match="no role"):
        confirm_review(files.csv, [{"subject_id": "P02", "role": "T2", "series": "2"}])


def test_multiple_stations_must_be_resolved(tmp_path: Path) -> None:
    """Multiple stations must be resolved."""
    rows = [
        series(number=6, description="Csp", sequence="T2", center_mm="0;0;0"),
        series(number=11, description="Tsp", sequence="T2", center_mm="0;0;-300"),
    ]
    _, files, _ = run_review(write_manifest(tmp_path, rows), ["T2"])
    with pytest.raises(UnresolvedRowsError, match="multiple_stations"):
        confirm_review(files.csv)
    done = confirm_review(files.csv, [{"subject_id": "P01", "role": "T2", "series": "11"}])
    assert done.confirmed["series_description"].tolist() == ["Tsp"]


def test_only_derived_picks_pass_confirmation(tmp_path: Path) -> None:
    """Only derived picks pass confirmation."""
    rows = [series(description="t1: Processed_CaPTk", is_derived=True)]
    _, files, _ = run_review(write_manifest(tmp_path, rows), ["T1"])
    done = confirm_review(files.csv)
    assert done.record["decisions"][0]["status_at_review"] == "only_derived"
    assert len(done.confirmed) == 1


# --------------------------------------------------------------------------- #
# End to end through the tools, and the flow diagram
# --------------------------------------------------------------------------- #


def test_tools_and_flow_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tools and flow end to end."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    rows = [
        series("P01", number=3, description="T1 SE", contrast="no"),
        series("P01", number=8, description="T1 SE repeat", contrast="no"),
        series("P01", number=5, description="FLAIR", sequence="FLAIR"),
        series("P02", number=3, description="T1", contrast="no"),
        series("P03", number=3, description="T1", contrast="no"),
        series("P03", number=5, description="FLAIR", sequence="FLAIR"),
        series("P03", number=9, description="T2", sequence="T2"),
    ]
    index = index_dir / "series_index.csv"
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(index, index=False)
    work = tmp_path / "work"
    selected = select_series(index, {"sequence": ["T1", "FLAIR"]}, output_dir=work, name="sel")
    reviewed = review_selection(Path(selected["selection_path"]), ["T1", "FLAIR"])
    assert reviewed["counts"]["ok"] == 4
    assert reviewed["counts"]["needs_decision"] == 1
    assert reviewed["counts"]["missing"] == 1
    assert reviewed["confirmed"] is False and reviewed["draft"] is True
    assert "NEVER start a roll-out" in reviewed["_render"]
    assert "confirm_selection(review_path=" in reviewed["next_step"]
    assert reviewed["needs_decision"][0]["suggestion"].startswith("#8")
    # A draft is never read as a selection.
    with pytest.raises(DraftSelectionError, match=r"DRAFT.*confirm_selection\(review_path="):
        build_flow([{"kind": "confirmed", "path": reviewed["review_record_path"]}])
    with pytest.raises(ValueError, match="same turn"):
        confirm_selection(Path(reviewed["review_csv_path"]), user_reply="yes")
    monkeypatch.setattr("medmcp_cohort.engine.review.MIN_REVIEW_AGE_S", 0.0)
    with pytest.raises(UnresolvedRowsError):
        confirm_selection(Path(reviewed["review_csv_path"]), user_reply="yes, go ahead")
    confirmed = confirm_selection(
        Path(reviewed["review_csv_path"]),
        user_reply="yes, take the suggestions",
        take_suggestions=True,
    )
    assert confirmed["n_subject_sessions_confirmed"] == 2
    assert confirmed["roles"] == ["T1", "FLAIR"]
    assert confirmed["excluded"][0]["subject_id"] == "P02"

    flow = build_flow(
        [
            {"kind": "selection", "path": selected["criteria_path"]},
            {"kind": "confirmed", "path": confirmed["provenance_path"]},
        ]
    )
    last = flow.steps[-1]
    assert last.source_kind == "confirmed"
    assert (last.remaining.subjects, last.remaining.series) == (2, 4)
    reasons = {reason.reason: reason.excluded for reason in last.reasons}
    assert reasons["no FLAIR series"].subjects == 1
    assert reasons["other series of the session, not chosen for a role"].series == 1
    alone = build_flow([{"kind": "confirmed", "path": confirmed["provenance_path"]}])
    assert alone.steps[-1].remaining.series == 4
    assert alone.steps[0].source_kind == "selection"


def test_review_refuses_a_manifest_from_an_older_index(tmp_path: Path) -> None:
    """Review refuses a manifest from an older index."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    index = index_dir / "series_index.csv"
    pd.DataFrame([series()], columns=pd.Index(INDEX_COLUMNS)).to_csv(index, index=False)
    selected = select_series(index, {}, output_dir=tmp_path / "work", name="sel")
    index.write_text(index.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"earlier version of the index.*select_series\("):
        review_selection(Path(selected["selection_path"]), ["T1"])
    # The out-of-date selection is archived, not left to be read as current.
    assert not Path(selected["selection_path"]).exists()
    assert list((tmp_path / "work" / "archive").glob("*_stale-sel/sel_series.csv"))


# --------------------------------------------------------------------------- #
# Index helpers this relies on
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("142530.123", "14:25:30"),
        ("14:25:30.5", "14:25:30"),
        ("2024-01-01T09:05:00", "09:05:00"),
        ("20240101142530", "14:25:30"),
        ("2024-01-01", ""),
        ("20240101", ""),
        ("n/a", ""),
        (None, ""),
    ],
)
def test_parse_time(value: object, expected: str) -> None:
    """Parse time."""
    assert parse_time(value) == expected


def test_an_index_without_acquisition_time_still_loads(tmp_path: Path) -> None:
    """An index without acquisition time still loads."""
    path = tmp_path / "series_index.csv"
    frame = pd.DataFrame([series()], columns=pd.Index(INDEX_COLUMNS))
    frame.drop(columns="acquisition_time").to_csv(path, index=False)
    assert load_index(path)["acquisition_time"].tolist() == [""]


# --------------------------------------------------------------------------- #
# Alternatives in one role
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("given", ["T2|STIR", "T2 or STIR", ["T2", "STIR"], "t2 | stir"])
def test_a_role_may_name_alternatives(given: str | list[str]) -> None:
    """``T2|STIR``, ``T2 or STIR`` and ``["T2", "STIR"]`` are one role labelled T2|STIR."""
    (role,) = parse_roles([given])
    assert (role.label, role.sequences, role.contrast, role.plane) == (
        "T2|STIR",
        ("T2", "STIR"),
        None,
        "",
    )


def test_alternatives_share_contrast_and_plane() -> None:
    """A contrast mark or plane holds for every alternative; disagreeing ones are refused."""
    roles = parse_roles(["T1|PD+contrast", "T2|STIR@sagittal", "FLAIR"])
    assert [r.label for r in roles] == ["T1|PD+contrast", "T2|STIR@sagittal", "FLAIR"]
    assert roles[0].contrast == "yes" and roles[1].plane == "sagittal"
    with pytest.raises(ValueError, match="different contrast states or planes"):
        parse_roles(["T1+contrast|T2-contrast"])
    with pytest.raises(ValueError, match="different contrast states or planes"):
        parse_roles([["T2@axial", "STIR@coronal"]])
    with pytest.raises(ValueError, match="overlap"):
        parse_roles(["T2|STIR", "STIR"])


def test_an_alternative_role_picks_one_series_among_both_sequences() -> None:
    """The rule order runs over T2 and STIR together: the thinner STIR wins here."""
    rows = [
        series(number=1, description="T2 TSE", sequence="T2", slice_thickness_mm=5.0),
        series(number=2, description="STIR", sequence="STIR", slice_thickness_mm=3.0),
        series(number=3, description="T1", sequence="T1"),
    ]
    asked = only_row(review_of(rows, ["T1", "T2 or STIR"]), "T2|STIR")
    assert asked.status == "needs_decision"
    assert asked.suggested["description"] == "STIR"
    review = review_of(rows, ["T1", "T2 or STIR"], prefer=["thinnest_slices"])
    row = only_row(review, "T2|STIR")
    assert row.status == "ok"
    assert row.chosen is not None and row.chosen["description"] == "STIR"
    assert len(row.candidates) == 2
    assert only_row(review, "T1").chosen["description"] == "T1"
    # A session with only one of the two sequences is still filled.
    lone = review_of([series(description="T2 TSE", sequence="T2")], [["T2", "STIR"]])
    assert only_row(lone).status == "ok"
    missing = review_of([series(description="T1", sequence="T1")], ["T2|STIR"])
    assert only_row(missing).status == "missing"
    assert "no T2|STIR series" in only_row(missing).reason


def test_confirmed_alternative_role_binds_one_row_in_the_core(tmp_path: Path) -> None:
    """The confirmed CSV labels the pick T2|STIR, so the core's role finds exactly one row."""
    rows = [
        series("P01", number=1, description="T1", sequence="T1"),
        series("P01", number=2, description="STIR", sequence="STIR"),
        series("P02", number=1, description="T1", sequence="T1"),
        series("P02", number=2, description="T2 TSE", sequence="T2"),
    ]
    manifest = write_manifest(tmp_path, rows)
    _, files, _ = run_review(manifest, ["T1", ["T2", "STIR"]])
    confirmation = confirm_review(files.csv)
    confirmed = pd.read_csv(confirmation.csv, dtype=str, keep_default_na=False)
    alternative = confirmed[confirmed["role"] == "T2|STIR"]
    assert list(alternative["sequence"]) == ["T2|STIR", "T2|STIR"]
    assert sorted(alternative["index_sequence"]) == ["STIR", "T2"]
    assert confirmation.record["core_role_labels"] == ["T1", "T2|STIR"]
    runs, skipped = core_runs(confirmation.csv, {"in_1": "T1", "in_2": "T2|STIR"})
    assert skipped == []
    assert len(runs) == 2


# --------------------------------------------------------------------------- #
# Rehearsal round: coverage, kernels, b-values, copies, reslice, confirmation
# --------------------------------------------------------------------------- #


def test_needle_guidance_series_at_52_percent_does_not_win() -> None:
    """U4 MSB-03755: a 52 mm needle-guidance series must not beat the 100 mm scan."""
    rows = [
        series(
            number=2,
            description="Pre Procedure",
            sequence="CT",
            modality="CT",
            n_slices=20,
            slice_thickness_mm=5.0,
            voxel_z_mm=5.0,
            extent_mm=100.0,
        ),
        series(
            number=3,
            description="",
            sequence="CT",
            modality="CT",
            n_slices=4,
            slice_thickness_mm=5.0,
            voxel_z_mm=5.0,
            extent_mm=52.0,
        ),
    ]
    asked = only_row(review_of(rows, ["CT@axial"]))
    assert asked.status == "needs_decision"
    assert asked.suggested["description"] == "Pre Procedure"
    assert "52%" in asked.suggestion
    row = only_row(review_of(rows, ["CT@axial"], prefer=["full_coverage", "latest_series"]))
    assert row.status == "needs_decision"
    assert row.chosen is None
    assert "52%" in row.reason
    assert "partial coverage?" in row.reason


def _ct(number: int, description: str, thickness: float, kernel: str) -> dict[str, object]:
    return series(
        number=number,
        description=description,
        sequence="CT",
        modality="CT",
        slice_thickness_mm=thickness,
        voxel_z_mm=thickness,
        n_slices=int(300 / thickness),
        sequence_evidence=f"modality CT, kernel {kernel}",
    )


def test_soft_tissue_role_prefers_the_soft_kernel_over_a_thinner_lung_one() -> None:
    """U4 MSB-05167: 'soft-tissue' keeps AXIAL ST 3.0 over the thinner AXIAL LG 2.0."""
    rows = [
        _ct(3, "AXIAL ST 3.0 X 3.0", 3.0, "Bf39f"),
        _ct(4, "AXIAL LG 2.0 X 1.0", 2.0, "Br59f"),
        _ct(5, "AXIAL LG 3.0 X 3.0", 3.0, "Br59f"),
    ]
    roles = parse_roles(["CT@axial soft-tissue"])
    assert roles[0].label == "CT@axial"
    assert roles[0].kernel == "soft-tissue"
    row = only_row(review_of(rows, ["CT@axial soft-tissue"]))
    assert row.status == "ok"
    assert row.chosen["description"] == "AXIAL ST 3.0 X 3.0"
    assert "requested_kernel" in row.reason
    lung = only_row(review_of(rows, ["CT lung@axial"]))
    assert lung.status == "needs_decision"  # two lung reconstructions: 2 mm and 3 mm
    assert lung.suggested["description"] == "AXIAL LG 2.0 X 1.0"
    thin = only_row(review_of(rows, ["CT lung@axial"], prefer=["thinnest_slices"]))
    assert thin.chosen["description"] == "AXIAL LG 2.0 X 1.0"
    unnamed = only_row(review_of(rows, ["CT@axial"]))
    assert unnamed.status == "needs_decision"
    assert "different kernels" in unnamed.reason


def test_kernel_class_from_description_then_kernel_code() -> None:
    """Description words decide first, then the ConvolutionKernel code or name."""
    assert kernel_class({"sequence": "CT", "series_description": "AXIAL ST 3.0"}) == "soft-tissue"
    assert kernel_class({"sequence": "CT", "series_description": "Lung 1mm"}) == "lung"
    coded = {"sequence": "CT", "series_description": "Thorax 1.0", "sequence_evidence": ""}
    assert kernel_class({**coded, "sequence_evidence": "modality CT, kernel B30f"}) == "soft-tissue"
    assert kernel_class({**coded, "sequence_evidence": "modality CT, kernel B70f"}) == "sharp"
    assert kernel_class({**coded, "sequence_evidence": "modality CT, kernel STANDARD"}) == (
        "soft-tissue"
    )
    assert kernel_class({**coded, "sequence_evidence": "modality CT, kernel BONE"}) == "bone"
    assert kernel_class({"sequence": "T1", "series_description": "ST"}) == ""
    with pytest.raises(ValueError, match="CT only"):
        parse_roles(["T2 soft-tissue"])


def test_b0_and_high_b_series_are_complementary() -> None:
    """U9 Siemens: a B0 series and its B1500 64-dir series belong together."""
    rows = [
        series(
            number=3,
            description="diff_mbep2d_1.5mm_AP_MB4_64DIR_B1500_BW1672",
            sequence="DWI",
            extent_mm=2.0,
        ),
        series(
            number=8,
            description="diff_mbep2d_1.5mm_AP_MB4_64DIR_B0",
            sequence="DWI",
            extent_mm=138.0,
        ),
    ]
    row = only_row(review_of(rows, ["DWI"]))
    assert row.status == "needs_decision"
    assert "complementary_series" in row.reason
    assert "b0 + b1500" in row.reason
    assert len(row.tied) == 2


def test_identical_copies_across_study_uids_collapse() -> None:
    """CMB MSB-01723 / MSB-04950: one acquisition in two StudyInstanceUIDs counts once."""
    copy = {"acquisition_time": "10:11:12", "modality": "CT", "sequence": "CT"}
    rows = [
        series(number=2, description="AXIAL", study_uid="1.2.840.1", **copy),
        series(number=2, description="AXIAL", study_uid="1.2.840.2", **copy),
    ]
    row = only_row(review_of(rows, ["CT@axial"]))
    assert row.status == "ok"
    assert "identical copies" in row.reason


def test_3d_series_in_another_plane_needs_reslice_not_missing() -> None:
    """U2: a session whose only T2 is a 3D sagittal SPACE is offered for reslicing."""
    rows = [
        series(
            "P01",
            number=4,
            description="T2 SAG SPACE",
            sequence="T2",
            plane="sagittal",
            is_3d=True,
            voxel_x_mm=0.9,
            voxel_y_mm=0.9,
            voxel_z_mm=0.9,
            slice_thickness_mm=0.9,
        ),
        series("P02", number=4, description="T2 sag", sequence="T2", plane="sagittal"),
        series("P03", number=4, description="Axial T2 tse", sequence="T2"),
    ]
    review = review_of(rows, ["T2@axial"])
    by_subject = {row.unit[1]: row for row in review.rows}
    assert by_subject["P01"].status == "needs_decision"
    assert "needs reslice" in by_subject["P01"].reason
    assert len(by_subject["P01"].tied) == 1
    assert by_subject["P02"].status == "missing"
    assert "too coarse to reslice" in by_subject["P02"].reason
    assert by_subject["P03"].status == "ok"


def test_reslice_pick_confirms_under_the_plane_role(tmp_path: Path) -> None:
    """Picking the 3D sagittal for T2@axial binds it to the role (index_plane kept)."""
    rows = [
        series(
            "P01", number=4, description="T2 SAG SPACE", sequence="T2", plane="sagittal", is_3d=True
        ),
    ]
    _, files, _ = run_review(write_manifest(tmp_path, rows), ["T2@axial"])
    with pytest.raises(UnresolvedRowsError):
        confirm_review(files.csv)
    done = confirm_review(files.csv, [{"subject_id": "P01", "role": "T2@axial", "series": "4"}])
    confirmed = done.confirmed.iloc[0]
    assert (confirmed["plane"], confirmed["index_plane"]) == ("axial", "sagittal")


def test_missing_plane_role_names_series_the_selection_filtered_out(tmp_path: Path) -> None:
    """U2: select_series filtered plane=axial; the review still names the 3D sagittal."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    rows = [
        series(
            "P01", number=4, description="T2 SAG SPACE", sequence="T2", plane="sagittal", is_3d=True
        ),
        series("P02", number=4, description="Axial T2 tse", sequence="T2"),
    ]
    index = index_dir / "series_index.csv"
    pd.DataFrame(rows, columns=pd.Index(INDEX_COLUMNS)).to_csv(index, index=False)
    selected = select_series(
        index, {"sequence": ["T2"], "plane": ["axial"]}, output_dir=tmp_path / "w", name="sel"
    )
    reviewed = review_selection(Path(selected["selection_path"]), ["T2@axial"])
    table = pd.read_csv(reviewed["review_csv_path"], dtype=str, keep_default_na=False)
    p01 = table[table["subject_id"] == "P01"].iloc[0]
    assert p01["status"] == "missing"
    assert "T2 SAG SPACE" in p01["reason"]
    assert "left out by the selection criteria" in p01["reason"]


@pytest.mark.parametrize(
    "note",
    [
        "User approved selection as is",
        "Automatic confirmation",
        "Confirmed by user via chat on 2025-09-29",
        "The doctor agreed to all picks",
        "approved by the clinician",
        "no objection",
        "",
        "  ",
        "...",
        "N/A",
    ],
)
def test_confirm_rejects_notes_that_are_not_the_users_reply(note: str) -> None:
    """Self-written confirmations (U1, U3, U7) are refused."""
    with pytest.raises(ValueError, match="not confirmed"):
        check_user_reply(note, {"rows": []})


@pytest.mark.parametrize(
    "reply",
    ["yes", "ok", "ja, passt", '"yes, but exclude P07"', "take series 7 for P02 on 2020-03-01"],
)
def test_confirm_accepts_short_verbatim_replies(reply: str) -> None:
    """Short replies, quotes and session dates in an override are a reply."""
    assert check_user_reply(reply, {"rows": []}) == reply.strip('"')


def test_confirm_rejects_text_copied_from_the_review() -> None:
    """A reason copied out of the review table is not the user's reply."""
    record = {"rows": [{"reason": "2 candidates; full_coverage: kept #2 'Pre Procedure'"}]}
    with pytest.raises(ValueError, match="copied from the review"):
        check_user_reply("full_coverage: kept #2 'Pre Procedure'", record)


def test_confirm_in_the_same_turn_as_the_review_is_refused() -> None:
    """A confirmation seconds after the review cannot answer it."""
    from datetime import UTC, datetime, timedelta

    now = datetime.now(tz=UTC)
    with pytest.raises(ValueError, match="same turn"):
        check_review_age({"created": now.isoformat()})
    check_review_age({"created": (now - timedelta(minutes=2)).isoformat()})


def test_confirm_selection_records_the_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The verbatim reply lands in the provenance record."""
    rows = [series("P01", number=3, description="T1")]
    _, files, _ = run_review(write_manifest(tmp_path, rows), ["T1"])
    with pytest.raises(ValueError, match="not the user's reply"):
        confirm_selection(files.csv, user_reply="User approved selection as is")
    monkeypatch.setattr("medmcp_cohort.engine.review.MIN_REVIEW_AGE_S", 0.0)
    done = confirm_selection(files.csv, user_reply="«ja, so übernehmen»")
    record = json.loads(Path(done["provenance_path"]).read_text(encoding="utf-8"))
    assert record["user_reply"] == "ja, so übernehmen"
