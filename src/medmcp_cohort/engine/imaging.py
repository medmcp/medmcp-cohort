"""Derive imaging biomarkers from segmentation masks.

Keeps the imaging dependency (nibabel) isolated to this module. The output is a
plain biomarker table (one row per subject) that feeds ``merge_biomarkers`` — so
how the volume is computed stays decoupled from how it is joined to clinical data.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

# Full 26-connectivity for counting 3D lesions.
_CONNECTIVITY = np.ones((3, 3, 3), dtype=int)


def lesion_volume_ml(mask_path: str | Path, *, threshold: float = 0.0) -> tuple[float, int]:
    """Compute lesion volume (mL) and lesion count from a NIfTI mask.

    Volume is voxel-spacing-aware: voxels above ``threshold`` are summed and
    scaled by the physical voxel size from the image header, so results are
    comparable across acquisitions with different resolutions.

    Args:
        mask_path: Path to a NIfTI lesion mask (``.nii``/``.nii.gz``).
        threshold: Voxels with value greater than this count as lesion (default 0).

    Returns:
        ``(volume_ml, n_lesions)`` where ``n_lesions`` is the number of connected
        components at 26-connectivity.
    """
    image = cast("nib.Nifti1Image", nib.load(str(mask_path)))
    data = np.asarray(image.dataobj)
    binary = data > threshold
    voxel_mm3 = float(np.abs(np.prod(image.header.get_zooms()[:3])))
    volume_ml = float(binary.sum()) * voxel_mm3 / 1000.0
    _, n_lesions = cast("tuple[np.ndarray, int]", ndimage.label(binary, structure=_CONNECTIVITY))
    return volume_ml, int(n_lesions)


def extract_lesion_volumes(
    masks: Mapping[str, str | Path],
    *,
    id_name: str = "subject_id",
    threshold: float = 0.0,
) -> pd.DataFrame:
    """Build a biomarker table of lesion volumes for a set of subjects.

    Args:
        masks: Mapping of subject id to that subject's lesion-mask path.
        id_name: Name for the identifier column in the output table.
        threshold: Lesion voxel threshold passed to :func:`lesion_volume_ml`.

    Returns:
        A DataFrame with columns ``[id_name, "lesion_volume_ml", "n_lesions"]``,
        ordered by subject id.
    """
    rows: list[dict[str, object]] = []
    for subject_id, mask_path in masks.items():
        volume_ml, n_lesions = lesion_volume_ml(mask_path, threshold=threshold)
        rows.append({id_name: subject_id, "lesion_volume_ml": volume_ml, "n_lesions": n_lesions})
    return pd.DataFrame(rows).sort_values(id_name).reset_index(drop=True)
