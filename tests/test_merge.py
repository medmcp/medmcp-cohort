"""Tests for merging biomarkers onto a cohort across id conventions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers


def _clinical_csv(tmp_path: Path) -> Path:
    """Clinical table with integer subject ids 1..30 and an EDSS column."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "subject_id": list(range(1, 31)),
            "edss": np.clip(np.round(rng.uniform(0, 7, 30) * 2) / 2, 0, 10),
        }
    )
    csv = tmp_path / "clinical.csv"
    frame.to_csv(csv, index=False)
    return csv


def _biomarker_csv(tmp_path: Path, n: int = 30) -> Path:
    """Biomarker table keyed by imaging-style ids (Patient-1..n)."""
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {
            "scan_id": [f"Patient-{i}" for i in range(1, n + 1)],
            "lesion_volume_ml": rng.gamma(2.0, 3.0, n),
        }
    )
    csv = tmp_path / "biomarkers.csv"
    frame.to_csv(csv, index=False)
    return csv


def test_merge_reconciles_conventions_and_adds_column(tmp_path: Path) -> None:
    """Patient-N biomarkers attach to integer-id clinical rows with full coverage."""
    cohort = ingest_table(_clinical_csv(tmp_path), tmp_path / "w", index_col="subject_id")
    result = merge_biomarkers(
        Path(cohort["anndata_path"]), _biomarker_csv(tmp_path), "scan_id", tmp_path / "w"
    )
    assert result["coverage"] == 1.0
    assert result["n_matched"] == 30
    assert "lesion_volume_ml" in result["added_columns"]
    assert not result["ambiguous"]
    assert Path(result["anndata_path"]).is_file()


def test_partial_merge_reports_unmatched(tmp_path: Path) -> None:
    """Biomarkers for a subset leave the rest unmatched and flagged for confirmation."""
    cohort = ingest_table(_clinical_csv(tmp_path), tmp_path / "w", index_col="subject_id")
    result = merge_biomarkers(
        Path(cohort["anndata_path"]),
        _biomarker_csv(tmp_path, n=20),  # only subjects 1..20 have a biomarker
        "scan_id",
        tmp_path / "w",
    )
    assert result["coverage"] < 1.0
    assert result["n_matched"] == 20
    assert result["unmatched_subjects"]  # subjects 21..30 surfaced
    assert result["needs_confirmation"] is True  # agent must stop and ask


def test_full_merge_previews_mapping_without_confirmation(tmp_path: Path) -> None:
    """A clean merge still exposes a sample mapping so the agent can show its work."""
    cohort = ingest_table(_clinical_csv(tmp_path), tmp_path / "w", index_col="subject_id")
    result = merge_biomarkers(
        Path(cohort["anndata_path"]), _biomarker_csv(tmp_path), "scan_id", tmp_path / "w"
    )
    assert result["needs_confirmation"] is False
    assert result["sample_mapping"]["1"] == "Patient-1"


def test_merged_biomarker_is_usable_in_correlation(tmp_path: Path) -> None:
    """A merged biomarker can be correlated with a clinical score end to end."""
    from medmcp_cohort.tools.stats import correlate

    cohort = ingest_table(_clinical_csv(tmp_path), tmp_path / "w", index_col="subject_id")
    merged = merge_biomarkers(
        Path(cohort["anndata_path"]), _biomarker_csv(tmp_path), "scan_id", tmp_path / "w"
    )
    result = correlate(Path(merged["anndata_path"]), x="lesion_volume_ml", y="edss")
    assert result["n"] == 30
    assert -1.0 <= result["r"] <= 1.0


def test_pattern_that_matches_nothing_is_reported_not_a_crash(tmp_path: Path) -> None:
    """An id_pattern that matches no subject writes empty columns and asks to confirm."""
    cohort = ingest_table(_clinical_csv(tmp_path), tmp_path / "w", index_col="subject_id")
    result = merge_biomarkers(
        Path(cohort["anndata_path"]),
        _biomarker_csv(tmp_path),
        "scan_id",
        tmp_path / "w",
        id_pattern=r"scan(\d+)",
    )
    assert result["coverage"] == 0.0
    assert result["needs_confirmation"]
    assert Path(result["anndata_path"]).is_file()


def test_pattern_with_zero_padded_ids_matches_integer_cohort_ids(tmp_path: Path) -> None:
    r"""``patient(\d+)`` on patient01..patient30 matches cohort ids 1..30 as integers.

    The shape of open_ms_data: patient_info.csv has patient_id 1, 2, ...; a
    lesion-volume table has the folder names patient01, patient02, ...
    """
    cohort = ingest_table(_clinical_csv(tmp_path), tmp_path / "w", index_col="subject_id")
    volumes = tmp_path / "lesion_volumes.csv"
    pd.DataFrame(
        {"subject": [f"patient{i:02d}" for i in range(1, 31)], "lesion_ml": np.arange(30.0)}
    ).to_csv(volumes, index=False)
    result = merge_biomarkers(
        Path(cohort["anndata_path"]),
        volumes,
        "subject",
        tmp_path / "w",
        id_pattern=r"patient(\d+)",
    )
    assert result["n_matched"] == 30
    assert result["coverage"] == 1.0
    assert "ids compared as integers" in result["id_strategy"]
    assert result["sample_mapping"]["1"] == "patient01"
