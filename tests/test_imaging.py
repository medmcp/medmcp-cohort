"""Tests for lesion-volume extraction from NIfTI masks (synthetic, no downloads)."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from medmcp_cohort.engine import lesion_volume_ml
from medmcp_cohort.tools.imaging import extract_lesion_volume


def _write_mask(path: Path, array: np.ndarray, spacing: float = 1.0) -> None:
    """Write a 3D array as a NIfTI mask with isotropic ``spacing`` (mm)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([spacing, spacing, spacing, 1.0])
    nib.save(nib.Nifti1Image(array.astype(np.uint8), affine), str(path))


def test_volume_is_spacing_aware(tmp_path: Path) -> None:
    """Volume scales with physical voxel size, not just voxel count."""
    array = np.zeros((10, 10, 10), dtype=np.uint8)
    array[:2, :2, :2] = 1  # 8 voxels
    mask_1mm = tmp_path / "m1.nii.gz"
    mask_2mm = tmp_path / "m2.nii.gz"
    _write_mask(mask_1mm, array, spacing=1.0)
    _write_mask(mask_2mm, array, spacing=2.0)

    vol_1mm, _ = lesion_volume_ml(mask_1mm)
    vol_2mm, _ = lesion_volume_ml(mask_2mm)
    assert vol_1mm == pytest.approx(8 * 1.0 / 1000.0)
    assert vol_2mm == pytest.approx(8 * 8.0 / 1000.0)  # 2mm^3 = 8x the volume


def test_counts_disconnected_lesions(tmp_path: Path) -> None:
    """Two separated blobs are counted as two lesions."""
    array = np.zeros((10, 10, 10), dtype=np.uint8)
    array[0:2, 0:2, 0:2] = 1
    array[7:9, 7:9, 7:9] = 1
    mask = tmp_path / "m.nii.gz"
    _write_mask(mask, array)
    _, n_lesions = lesion_volume_ml(mask)
    assert n_lesions == 2


def test_extract_tool_builds_table_and_derives_ids(tmp_path: Path) -> None:
    """The tool discovers per-subject masks by glob and derives ids from folders."""
    for i in (1, 2, 3):
        array = np.zeros((8, 8, 8), dtype=np.uint8)
        array[: i + 1, :2, :2] = 1  # different burden per subject
        _write_mask(tmp_path / "masks" / f"Patient-{i}" / f"{i}-LesionSeg-Flair.nii.gz", array)

    result = extract_lesion_volume(
        tmp_path / "masks", output_dir=tmp_path / "out", mask_glob="*LesionSeg-Flair.nii.gz"
    )
    assert result["n_subjects"] == 3
    assert "lesion_volume_ml" in result["columns"]
    assert set(result["preview"]) == {"Patient-1", "Patient-2", "Patient-3"}
    assert Path(result["table_path"]).is_file()


def test_ambiguous_glob_is_rejected(tmp_path: Path) -> None:
    """A glob matching several masks per subject is an error, not a silent pick."""
    array = np.ones((4, 4, 4), dtype=np.uint8)
    _write_mask(tmp_path / "masks" / "Patient-1" / "1-LesionSeg-Flair.nii.gz", array)
    _write_mask(tmp_path / "masks" / "Patient-1" / "1-LesionSeg-T1.nii.gz", array)
    with pytest.raises(ValueError, match="collide"):
        extract_lesion_volume(
            tmp_path / "masks", output_dir=tmp_path / "out", mask_glob="*LesionSeg*.nii.gz"
        )
