"""Tests for longitudinal (subject + session) support.

Stresses the case the cross-sectional path could not handle: multiple timepoints
per subject, with subject AND session conventions differing between the clinical
table and the imaging side.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from medmcp_cohort.engine import parse_session
from medmcp_cohort.tools.imaging import extract_lesion_volume
from medmcp_cohort.tools.ingest import ingest_table
from medmcp_cohort.tools.merge import merge_biomarkers


def test_parse_session_handles_common_tokens() -> None:
    """Session parsing covers BIDS, Open MS, and explicit patterns."""
    assert parse_session("study2_FLAIR.nii.gz") == "2"
    assert parse_session("sub-01_ses-03") == "3"
    assert parse_session("scanA", pattern=r"scan(?P<session>\w+)") == "A"
    assert parse_session("baseline_flair.nii") is None


def _write_mask(path: Path, n_voxels: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.zeros((10, 10, 10), dtype=np.uint8)
    array.flat[:n_voxels] = 1
    nib.save(nib.Nifti1Image(array, np.eye(4)), str(path))


def test_extract_longitudinal_produces_one_row_per_session(tmp_path: Path) -> None:
    """With a session pattern, two timepoints per subject become two rows."""
    for subject in (1, 2):
        for study in (1, 2):
            _write_mask(
                tmp_path / "masks" / f"patient0{subject}" / f"study{study}_LesionSeg.nii.gz",
                n_voxels=subject * 10 + study,
            )
    result = extract_lesion_volume(
        tmp_path / "masks",
        output_dir=tmp_path / "out",
        mask_glob="*LesionSeg.nii.gz",
        session_pattern=r"study(?P<session>\d+)",
    )
    assert result["longitudinal"] is True
    assert result["n_rows"] == 4
    assert result["n_subjects"] == 2
    assert "session" in result["columns"]


def test_longitudinal_merge_bridges_subject_and_session_conventions(tmp_path: Path) -> None:
    """Clinical (1, T1) joins imaging (patient01, study1) across both conventions."""
    # Clinical: integer subjects, 'T<n>' sessions, one EDSS per visit.
    clinical = pd.DataFrame(
        {
            "subject_id": [1, 1, 2, 2],
            "visit": ["T1", "T2", "T1", "T2"],
            "edss": [2.0, 2.5, 4.0, 3.5],
        }
    )
    clinical_csv = tmp_path / "clinical.csv"
    clinical.to_csv(clinical_csv, index=False)
    cohort = ingest_table(clinical_csv, tmp_path / "w", index_col="subject_id", session_col="visit")

    # Imaging: 'patient0N' folders, 'study<n>' sessions.
    for subject in (1, 2):
        for study in (1, 2):
            _write_mask(
                tmp_path / "masks" / f"patient0{subject}" / f"study{study}_LesionSeg.nii.gz",
                n_voxels=subject * 10 + study,
            )
    volumes = extract_lesion_volume(
        tmp_path / "masks",
        output_dir=tmp_path / "w",
        mask_glob="*LesionSeg.nii.gz",
        session_pattern=r"study(?P<session>\d+)",
    )

    merged = merge_biomarkers(
        Path(cohort["anndata_path"]),
        Path(volumes["table_path"]),
        "subject_id",
        tmp_path / "w",
        session_column="session",
    )
    assert merged["coverage"] == 1.0  # all 4 subject-visits matched
    assert merged["n_matched"] == 4
    assert "lesion_volume_ml" in merged["added_columns"]
    assert not merged["needs_confirmation"]
