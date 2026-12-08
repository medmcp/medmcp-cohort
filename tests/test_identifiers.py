"""Tests for data-driven id resolution.

The point is that the resolver is NOT told the convention — it infers the right
extraction from the data. Each test feeds raw ids in some convention and asserts
a clean match emerges, with no per-dataset configuration.
"""

from __future__ import annotations

from medmcp_cohort.engine import resolve_id_mapping


def test_mendeley_folder_vs_clinical_auto_matches() -> None:
    """Clinical ``1..N`` and imaging ``Patient-1..N`` resolve fully, no config."""
    clinical = list(range(1, 61))
    imaging = [f"Patient-{i}" for i in range(1, 61)]
    match = resolve_id_mapping(clinical, imaging)
    assert match.coverage == 1.0
    assert match.mapping["1"] == "Patient-1"
    assert not match.unmatched_left


def test_bids_session_suffix_does_not_fool_resolver() -> None:
    """``sub-00N_ses-02`` matches subject N, not the session — chosen by bijection."""
    clinical = [1, 2, 3]
    imaging = ["sub-001_ses-02", "sub-002_ses-02", "sub-003_ses-02"]
    match = resolve_id_mapping(clinical, imaging)
    assert match.coverage == 1.0
    assert match.mapping["1"] == "sub-001_ses-02"  # session '02' would collide


def test_brats_version_prefix_does_not_fool_resolver() -> None:
    """``BraTS20_Training_00N`` matches N; the shared ``20`` is rejected by collision."""
    clinical = [1, 2, 3]
    imaging = ["BraTS20_Training_001", "BraTS20_Training_002", "BraTS20_Training_003"]
    match = resolve_id_mapping(clinical, imaging)
    assert match.coverage == 1.0
    assert match.mapping["2"] == "BraTS20_Training_002"


def test_identical_strings_match_without_digit_extraction() -> None:
    """Non-numeric ids match on case-folded spelling, not invented digits."""
    match = resolve_id_mapping(["A12", "B7"], ["a12", "b7"])
    assert match.strategy == "casefold"
    assert match.coverage == 1.0


def test_collision_is_flagged_not_guessed() -> None:
    """Two right ids sharing a key are left unmatched and flagged ambiguous."""
    match = resolve_id_mapping(["1"], ["Patient-1", "Control-1"])
    assert match.ambiguous
    assert "1" in match.unmatched_left


def test_partial_overlap_reports_unmatched() -> None:
    """Ids present on only one side are reported, not silently dropped."""
    match = resolve_id_mapping([1, 2, 3], ["Patient-1", "Patient-3"])
    assert match.mapping == {"1": "Patient-1", "3": "Patient-3"}
    assert match.unmatched_left == ["2"]


def test_explicit_pattern_override_bridges_zero_padding() -> None:
    """A user-supplied regex (the escalation escape hatch) forces id extraction."""
    match = resolve_id_mapping(
        ["sub-001", "sub-002"], ["sub-1", "sub-2"], pattern=r"sub-(?P<subject>\d+)"
    )
    assert match.strategy == "explicit (ids compared as integers)"
    assert match.coverage == 1.0
    assert match.mapping["sub-001"] == "sub-1"  # 001 and 1 reconcile


def test_pattern_on_one_side_and_integer_ids_on_the_other() -> None:
    r"""``patient(\d+)`` extracts ``01``; cohort ids ``1`` are taken as written; 01 == 1."""
    match = resolve_id_mapping(
        [1, 2, 10], ["patient01", "patient02", "patient10"], pattern=r"patient(\d+)"
    )
    assert match.coverage == 1.0
    assert match.mapping == {"1": "patient01", "2": "patient02", "10": "patient10"}
    assert "ids compared as integers" in match.strategy
    assert "pattern matched no left id" in match.strategy


def test_pattern_keys_that_are_not_all_digits_match_as_strings() -> None:
    """Mixed keys stay strings: ``A01`` does not become ``A1``, ``01`` is not ``1``."""
    match = resolve_id_mapping(["A01", "01"], ["x-A01", "x-1"], pattern=r"x-(\w+)")
    assert match.mapping == {"A01": "x-A01"}
    assert "integers" not in match.strategy
