"""Series names from real collections that earlier rules misread (no downloads).

soft-tissue-sarcoma (``T2ST``, ``AXT1``, ``Aligned_STIRtoPET_BOX``, ``AX IR``) and
LUMIERE (``CT1`` = contrast-enhanced T1).
"""

from __future__ import annotations

import pytest

from medmcp_cohort.engine.series_rules import (
    AcquisitionParams,
    classify_contrast,
    classify_sequence,
)

# --------------------------------------------------------------------------- #
# Sequence names (soft-tissue-sarcoma, LUMIERE)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("description", "scanning", "expected"),
    [
        ("T2ST LT - RESEARCH", "IR", "STIR"),  # Philips T2-weighted STIR
        ("Aligned_STIRtoPET_BOX", "IR", "STIR"),  # an MR aligned to PET is not a PET
        ("Aligned_T1toPET_BOX", "SE", "T1"),
        ("AXT1", "SE", "T1"),
        ("AXIALT1", "SE", "T1"),
        ("AXIALT2 FSE FS", "RM", "T2"),
        ("KNEE       *AXT2SP", "SE", "T2"),
        ("SAGSTIR", "IR", "STIR"),
        ("T2SP LT - RESEARCH", "SE", "T2"),
        ("IR_FSPGR", "GR", "T1"),  # a vendor T1 term wins over a bare IR
        ("Ax T1 FLAIR", "IR", "T1"),
        ("2-AX  Stir irFSE H  DRT - RESEARCH", "IR", "STIR"),
    ],
)
def test_sarcoma_style_names(description: str, scanning: str, expected: str) -> None:
    """Glued plane words, Philips T2ST and PET-aligned MR copies get the right label."""
    label = classify_sequence(
        [("description", description)],
        modality="MR",
        params=AcquisitionParams(scanning_sequence=scanning),
    )
    assert label.label == expected, label


def test_bare_ir_is_read_by_inversion_time() -> None:
    """``AX IR`` is STIR by short TI, FLAIR by long TI, low-confidence STIR without TI."""

    def label(ti: float | None) -> tuple[str, str]:
        found = classify_sequence(
            [("description", "AX IR - RESEARCH")],
            modality="MR",
            params=AcquisitionParams(ti_ms=ti, scanning_sequence="IR"),
        )
        return found.label, found.confidence

    assert label(150) == ("STIR", "medium")
    assert label(2500) == ("FLAIR", "medium")
    assert label(900) == ("T1", "medium")
    assert label(None) == ("STIR", "low")


def test_ct1_is_a_contrast_enhanced_t1_not_a_ct() -> None:
    """``CT1.nii.gz`` is T1 with contrast; ``CT.nii.gz`` and a CT modality stay CT."""
    ct1 = classify_sequence([("filename", "CT1")])
    assert (ct1.label, ct1.confidence) == ("T1", "high")
    assert classify_contrast([("filename", "CT1")], sequence="T1")[0] == "yes"
    assert classify_contrast([("filename", "T1")], sequence="T1")[0] == "unknown"
    assert classify_sequence([("filename", "CT")]).label == "CT"
    assert classify_sequence([("description", "CT1")], modality="CT").label == "CT"
    assert classify_sequence([("filename", "t1ce")]).label == "T1"


def test_pet_and_ct_words_do_not_label_an_mr_series() -> None:
    """In an MR series, ``PET`` or ``CT`` in the name never become the sequence."""
    assert classify_sequence([("description", "PET aligned")], modality="MR").label == "unknown"
    assert classify_sequence([("description", "PET aligned")]).label == "PET"
