"""What the pixels show: body region of a series, from one thumbnail.

Headers and names say what a series is supposed to be; this looks at the image.
One thumbnail per series (the middle slice in the acquisition plane, windowed to
the 1st-99th percentile) goes through BiomedCLIP (Zhang et al. 2023, MIT), a
CLIP model trained on PubMed figure-caption pairs, as zero-shot classification:
the image is compared with a few text prompts per body region and the softmax over
regions is the answer. Nothing is trained here, and nothing leaves the machine:
the weights are baked into the image's Hugging Face cache and loaded offline.

Measured on 159 open-data series with known regions (head, spine, chest, heart,
abdomen, pelvis, extremity): 81 % right overall; 95 % right on the 70 % of series
where the model is at least 0.8 sure. Below that a series is reported as unsure.

The result sits next to the header-based values in the series table; it settles
series whose headers say nothing, and ``check_dataset`` reports series where
header and pixels disagree.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
#: Below this probability a series is reported as unsure.
CONFIDENT = 0.8

# Body regions as the series table names them, with the words the prompts use.
REGIONS: dict[str, tuple[str, ...]] = {
    "head": ("brain", "head", "skull"),
    "neck": ("neck",),
    "chest": ("chest", "lungs", "thorax"),
    "heart": ("heart", "cardiac"),
    "breast": ("breast",),
    "abdomen": ("abdomen", "liver", "kidneys"),
    "pelvis": ("pelvis", "prostate", "bladder"),
    "spine": ("spine", "vertebrae", "lumbar spine"),
    "extremity": ("thigh", "knee", "leg", "arm"),
}
_TEMPLATES = (
    "this is a {mod} image of the {word}",
    "a {mod} scan of the {word}",
    "{word} {mod}",
)
_MOD_WORD = {"MR": "MRI", "CT": "CT", "PT": "PET", "": "medical"}


_FRACTIONS = (0.4, 0.5, 0.6)


def thumbnails_from_volume(data: np.ndarray, spacing: Sequence[float]) -> list[np.ndarray]:
    """Three slices (40/50/60 % along the acquisition axis) of a 3D volume, as 2D.

    The acquisition (slice) axis is the one with the largest spacing; ties go to
    the axis with the fewest voxels. Several slices keep one odd slice (a b0
    image, the edge of a crop) from deciding alone.
    """
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim == 2:
        return [data.astype(np.float32)]
    order = sorted(range(3), key=lambda a: (-float(spacing[a]), data.shape[a]))
    axis = order[0]
    n = data.shape[axis]
    idx = sorted({min(n - 1, int(n * f)) for f in _FRACTIONS})
    return [np.take(data, i, axis=axis).astype(np.float32) for i in idx]


def thumbnails_from_dicom(files: Sequence[Path]) -> list[np.ndarray]:
    """Three instances (40/50/60 % of a series sorted by position), as 2D."""
    import pydicom

    headers: list[tuple[float, Path]] = []
    for f in files:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            continue
        pos = ds.get("ImagePositionPatient")
        iop = ds.get("ImageOrientationPatient")
        if pos is not None and iop is not None and len(iop) == 6:
            normal = np.cross(np.asarray(iop[:3], float), np.asarray(iop[3:], float))
            key = float(np.dot(normal, np.asarray(pos, float)))
        else:
            key = float(ds.get("InstanceNumber", 0) or 0)
        headers.append((key, f))
    if not headers:
        return []
    headers.sort()
    n = len(headers)
    out: list[np.ndarray] = []
    for i in sorted({min(n - 1, int(n * f)) for f in _FRACTIONS}):
        ds = pydicom.dcmread(headers[i][1])
        try:
            arr = np.asarray(ds.pixel_array, dtype=np.float32)
        except Exception:
            continue
        if arr.ndim == 3:  # multi-frame or RGB
            arr = arr.mean(axis=-1) if arr.shape[-1] in (3, 4) else arr[arr.shape[0] // 2]
        slope = float(ds.get("RescaleSlope", 1) or 1)
        intercept = float(ds.get("RescaleIntercept", 0) or 0)
        out.append(arr * slope + intercept)
    return out


def thumbnails_from_nifti(path: Path) -> list[np.ndarray]:
    """Three slices in the acquisition plane of a NIfTI image."""
    import nibabel as nib

    try:
        img = cast("Any", nib.load(path))
        zooms = img.header.get_zooms()[:3]
        data = np.asanyarray(img.dataobj, dtype=np.float32)
    except Exception:
        return []
    return thumbnails_from_volume(data, zooms)


def to_rgb(slice2d: np.ndarray, modality: str = "", size: int = 224) -> Any:
    """Window, pad to square, resize: a PIL RGB image.

    CT gets a fixed soft-tissue window in Hounsfield units (-160 to 240), as a
    radiologist would look at it; everything else the 1st-99th percentile.
    """
    from PIL import Image

    arr = np.nan_to_num(slice2d.astype(np.float32))
    if modality == "CT" and float(arr.min()) < -500:
        lo, hi = -160.0, 240.0
    else:
        lo, hi = np.percentile(arr, [1, 99]) if arr.size else (0.0, 1.0)
    arr = np.clip((arr - lo) / max(float(hi - lo), 1e-6), 0, 1)
    h, w = arr.shape
    side = max(h, w)
    canvas = np.zeros((side, side), np.float32)
    canvas[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = arr
    img = Image.fromarray((canvas * 255).astype(np.uint8)).resize((size, size))
    return img.convert("RGB")


@dataclass
class RegionGuess:
    """The most likely body region and how sure the model is."""

    region: str
    probability: float
    runner_up: str
    runner_up_probability: float


class RegionClassifier:
    """BiomedCLIP zero-shot body-region classifier (CPU is enough)."""

    def __init__(self) -> None:
        """Load the model and tokenizer (from the local cache; a few seconds)."""
        # The "pixels" extra; installed in the image, not in every dev environment.
        import open_clip  # pyright: ignore[reportMissingImports, reportMissingTypeStubs]
        import torch  # pyright: ignore[reportMissingImports]

        self._torch = torch
        self.model, self.preprocess = open_clip.create_model_from_pretrained(MODEL_ID)
        self.tokenizer = open_clip.get_tokenizer(MODEL_ID)
        self.model.eval()
        self._text_cache: dict[str, Any] = {}

    def _text_features(self, modality: str) -> Any:
        if modality in self._text_cache:
            return self._text_cache[modality]
        torch = self._torch
        mod = _MOD_WORD.get(modality, "medical")
        feats = []
        with torch.no_grad():
            for words in REGIONS.values():
                prompts = [t.format(mod=mod, word=w) for w in words for t in _TEMPLATES]
                emb = self.model.encode_text(self.tokenizer(prompts))
                emb = emb / emb.norm(dim=-1, keepdim=True)
                mean = emb.mean(dim=0)
                feats.append(mean / mean.norm())
        stacked = torch.stack(feats)
        self._text_cache[modality] = stacked
        return stacked

    def classify(
        self, series: Sequence[Sequence[Any]], modalities: Sequence[str]
    ) -> list[RegionGuess]:
        """One guess per series from its thumbnails (probabilities averaged).

        *modalities* (``MR``, ``CT`` …) pick the prompt wording.
        """
        torch = self._torch
        names = list(REGIONS)
        out: list[RegionGuess] = []
        with torch.no_grad():
            for images, mod in zip(series, modalities, strict=True):
                batch = torch.stack([self.preprocess(im) for im in images])
                img = self.model.encode_image(batch)
                img = img / img.norm(dim=-1, keepdim=True)
                scale = self.model.logit_scale.exp()
                probs = (scale * img @ self._text_features(mod).T).softmax(dim=-1).mean(dim=0)
                top = torch.topk(probs, 2)
                out.append(
                    RegionGuess(
                        names[int(top.indices[0])],
                        round(float(top.values[0]), 3),
                        names[int(top.indices[1])],
                        round(float(top.values[1]), 3),
                    )
                )
        return out


def _series_files(path: Path, series_uid: str) -> list[Path]:
    """DICOM files of one series in its folder (a folder may hold several)."""
    import pydicom

    files = sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith("."))
    if not series_uid:
        return files
    out: list[Path] = []
    for f in files:
        try:
            uid = str(
                pydicom.dcmread(
                    f, stop_before_pixels=True, specific_tags=["SeriesInstanceUID"]
                ).get("SeriesInstanceUID", "")
            )
        except Exception:
            continue
        if uid == series_uid:
            out.append(f)
    return out


def series_thumbnails(path: str, input_kind: str, series_uid: str) -> list[np.ndarray]:
    """Thumbnails for one row of the series table."""
    p = Path(path)
    if p.is_dir():
        return thumbnails_from_dicom(_series_files(p, series_uid))
    if p.name.endswith((".nii", ".nii.gz")):
        return thumbnails_from_nifti(p)
    if input_kind == "dicom" and p.is_file():
        return thumbnails_from_dicom([p])
    return []


#: File next to ``series_index.csv`` with what the pixels show.
PIXEL_REGIONS_FILENAME = "pixel_regions.csv"
PIXEL_REGION_COLUMNS = (
    "series_uid",
    "path",
    "pixel_region",
    "pixel_region_p",
    "runner_up",
    "runner_up_p",
    "status",
)


def identify_regions(
    rows: Sequence[dict[str, str]],
    classifier: RegionClassifier | None = None,
    batch: int = 16,
) -> list[dict[str, object]]:
    """Body region from the pixels for each series row.

    Each row needs ``path``, ``input_kind``, ``series_uid`` and ``modality``.

    ``status`` is ``ok`` (p ≥ ``CONFIDENT``), ``unsure`` (below) or
    ``unreadable`` (no thumbnail could be made).
    """
    clf = classifier or RegionClassifier()
    out: list[dict[str, object]] = []
    pending: list[tuple[dict[str, str], list[Any]]] = []

    def flush() -> None:
        if not pending:
            return
        guesses = clf.classify(
            [imgs for _, imgs in pending], [r.get("modality", "") for r, _ in pending]
        )
        for (row, _), g in zip(pending, guesses, strict=True):
            out.append(
                {
                    "series_uid": row.get("series_uid", ""),
                    "path": row.get("path", ""),
                    "pixel_region": g.region if g.probability >= CONFIDENT else "",
                    "pixel_region_p": g.probability,
                    "runner_up": g.runner_up,
                    "runner_up_p": g.runner_up_probability,
                    "status": "ok" if g.probability >= CONFIDENT else "unsure",
                }
            )
        pending.clear()

    for row in rows:
        arrays = series_thumbnails(
            row.get("path", ""), row.get("input_kind", ""), row.get("series_uid", "")
        )
        if not arrays:
            out.append(
                {
                    "series_uid": row.get("series_uid", ""),
                    "path": row.get("path", ""),
                    "pixel_region": "",
                    "pixel_region_p": 0.0,
                    "runner_up": "",
                    "runner_up_p": 0.0,
                    "status": "unreadable",
                }
            )
            continue
        pending.append((row, [to_rgb(a, row.get("modality", "")) for a in arrays]))
        if len(pending) >= batch:
            flush()
    flush()
    return out
