"""Body region from pixels: thumbnails, windowing, and the header-vs-pixels check.

The image model itself is not run here (its weights live in the image); the
check is fed a ``pixel_regions.csv`` as ``identify_body_regions`` writes it.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from medmcp_cohort.engine.dataset_query import load_index, resolve_index_path
from medmcp_cohort.engine.pixels import (
    PIXEL_REGION_COLUMNS,
    PIXEL_REGIONS_FILENAME,
    series_thumbnails,
    thumbnails_from_volume,
    to_rgb,
)
from medmcp_cohort.tools.dataset import check_dataset, index_dataset
from tests.dataset_fixtures import write_series


def test_thumbnails_follow_the_acquisition_axis() -> None:
    """Thick slices along z: three axial slices at 40/50/60 %."""
    vol = np.zeros((64, 64, 20), np.float32)
    vol[:, :, 8] = 1.0
    thumbs = thumbnails_from_volume(vol, (0.5, 0.5, 5.0))
    assert len(thumbs) == 3 and all(t.shape == (64, 64) for t in thumbs)
    assert thumbs[0].max() == 1.0  # slice 8 = 40 % of 20


def test_ct_gets_a_soft_tissue_window() -> None:
    """Air at -1000 HU and bone at 1500 HU clip to black and white."""
    ct = np.array([[-1000.0, 40.0], [240.0, 1500.0]], np.float32)
    img = np.asarray(to_rgb(ct, "CT", size=2))[..., 0]
    assert img[0, 0] == 0 and img[1, 1] == 255


def test_dicom_series_thumbnails(tmp_path: Path) -> None:
    """A synthetic DICOM series gives thumbnails from its own files."""
    write_series(tmp_path / "s", patient="P1", study_date="20200101", description="t1")
    files = sorted((tmp_path / "s").iterdir())
    assert series_thumbnails(str(tmp_path / "s"), "dicom", "") != []
    assert files


def _with_pixels(tmp_path: Path, region: str, p: float, body_part: str) -> pd.DataFrame:
    root = tmp_path / "d"
    write_series(
        root / "a",
        patient="P1",
        study_date="20200101",
        description="t2_tse_sag",
        BodyPartExamined=body_part,
    )
    out = tmp_path / "work"
    index_dataset(root, out)
    index = load_index(resolve_index_path(out))
    row = index.iloc[0]
    pd.DataFrame(
        [
            {
                "series_uid": row["series_uid"],
                "path": row["path"],
                "pixel_region": region,
                "pixel_region_p": p,
                "runner_up": "chest",
                "runner_up_p": 1 - p,
                "status": "ok",
            }
        ],
        columns=pd.Index(PIXEL_REGION_COLUMNS),
    ).to_csv(resolve_index_path(out).with_name(PIXEL_REGIONS_FILENAME), index=False)
    findings = pd.read_csv(check_dataset(out)["discrepancies_path"], keep_default_na=False)
    return cast("pd.DataFrame", findings[findings["kind"] == "body_part_vs_pixels"])


def test_header_brain_but_image_spine_is_a_finding(tmp_path: Path) -> None:
    """BodyPartExamined BRAIN, image confidently pelvis: reported with both values."""
    hits = _with_pixels(tmp_path, "pelvis", 0.97, "BRAIN")
    assert len(hits) == 1
    assert "says head" in hits.iloc[0]["what"] and "pelvis" in hits.iloc[0]["what"]


def test_neighbouring_regions_and_unsure_guesses_are_not(tmp_path: Path) -> None:
    """Thoracic spine shown as chest is compatible; a guess under 0.9 is never a finding."""
    assert _with_pixels(tmp_path / "a", "chest", 0.99, "TSPINE").empty
    assert _with_pixels(tmp_path / "b", "pelvis", 0.85, "BRAIN").empty
