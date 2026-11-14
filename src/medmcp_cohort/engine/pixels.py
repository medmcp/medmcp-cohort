"""What the pixels show: body region of a series, and a sequence hint for brain MR.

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

:func:`second_opinion` adds, for brain MR series whose header sequence is
``unknown`` or low-confidence, a T1 / T2 / FLAIR hint (the classes BiomedCLIP
recognised well; DWI, ADC, STIR and PD prompts compete so those images get no
hint) above :data:`SEQUENCE_HINT_MIN_P`. Hints are stored apart from the index
(``pixel_hints.csv``, ``pixel_source = "pixels, unverified"``) and never replace
a header label.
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

#: Sequences a pixel hint may name: those BiomedCLIP recognised on brain MR in the
#: 13 Nov 2026 test (T1 31/33, T2 18/20, FLAIR 8/8). The other prompts are there so
#: that a DWI, ADC map, STIR or PD image is not forced into one of these three;
#: when one of them wins, there is no hint.
HINT_SEQUENCES: tuple[str, ...] = ("T1", "T2", "FLAIR")
SEQUENCE_PROMPTS: dict[str, str] = {
    "T1": "this is a T1-weighted MRI image",
    "T2": "this is a T2-weighted MRI image",
    "FLAIR": "this is a FLAIR MRI image",
    "DWI": "this is a diffusion-weighted MRI image",
    "ADC": "this is an apparent diffusion coefficient (ADC) map",
    "STIR": "this is a STIR MRI image with fat suppression",
    "PD": "this is a proton density weighted MRI image",
}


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

    def _sequence_features(self) -> Any:
        if "__sequence__" not in self._text_cache:
            torch = self._torch
            with torch.no_grad():
                emb = self.model.encode_text(self.tokenizer(list(SEQUENCE_PROMPTS.values())))
                self._text_cache["__sequence__"] = emb / emb.norm(dim=-1, keepdim=True)
        return self._text_cache["__sequence__"]

    def _image_features(self, images: Sequence[Any]) -> Any:
        torch = self._torch
        batch = torch.stack([self.preprocess(im) for im in images])
        img = self.model.encode_image(batch)
        return img / img.norm(dim=-1, keepdim=True)

    def _region_guess(self, img: Any, modality: str) -> RegionGuess:
        torch = self._torch
        names = list(REGIONS)
        scale = self.model.logit_scale.exp()
        probs = (scale * img @ self._text_features(modality).T).softmax(dim=-1).mean(dim=0)
        top = torch.topk(probs, 2)
        return RegionGuess(
            names[int(top.indices[0])],
            round(float(top.values[0]), 3),
            names[int(top.indices[1])],
            round(float(top.values[1]), 3),
        )

    def _sequence_probs(self, img: Any) -> dict[str, float]:
        scale = self.model.logit_scale.exp()
        probs = (scale * img @ self._sequence_features().T).softmax(dim=-1).mean(dim=0)
        return {name: float(probs[i]) for i, name in enumerate(SEQUENCE_PROMPTS)}

    def sequence_probabilities(self, series: Sequence[Sequence[Any]]) -> list[dict[str, float]]:
        """Per series, the probability of each :data:`SEQUENCE_PROMPTS` class.

        The softmax runs per thumbnail over every class; the probabilities are then
        averaged over the series' thumbnails.
        """
        with self._torch.no_grad():
            return [self._sequence_probs(self._image_features(images)) for images in series]

    def region_and_sequence(
        self, images: Sequence[Any], modality: str
    ) -> tuple[RegionGuess, dict[str, float]]:
        """Body region and sequence probabilities of one series, from one encoding."""
        with self._torch.no_grad():
            img = self._image_features(images)
            return self._region_guess(img, modality), self._sequence_probs(img)

    def classify(
        self, series: Sequence[Sequence[Any]], modalities: Sequence[str]
    ) -> list[RegionGuess]:
        """One guess per series from its thumbnails (probabilities averaged).

        *modalities* (``MR``, ``CT`` …) pick the prompt wording.
        """
        with self._torch.no_grad():
            return [
                self._region_guess(self._image_features(images), mod)
                for images, mod in zip(series, modalities, strict=True)
            ]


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


# --------------------------------------------------------------------------- #
# Second opinion: a sequence hint for brain MR, a region where headers are silent
# --------------------------------------------------------------------------- #

#: A sequence hint is given only at or above this probability. Calibrated on 1,658
#: open brain MR series with known sequences from 22 datasets (24 sets; 14 Nov 2026,
#: scripts/evaluate_pixel_sequence.py): the lowest threshold whose precision has a
#: Wilson 95 % lower bound of at least 95 %, with no dataset of 5+ hints below 90 %.
#: There 837 of 842 hints were right (99.4 %, 95 % CI 98.6-99.7 %); 57 % of the
#: T1/T2/FLAIR series got a hint, and 199 of 200 DWI/ADC/perfusion series none.
SEQUENCE_HINT_MIN_P = 0.71
#: How every pixel-derived value is labelled wherever it is shown.
PIXEL_SOURCE = "pixels, unverified"
#: File next to ``series_index.csv`` with the second opinion per series.
PIXEL_HINTS_FILENAME = "pixel_hints.csv"
PIXEL_HINT_COLUMNS = (
    "series_uid",
    "path",
    "subject_id",
    "session_id",
    "series_description",
    "header_sequence",
    "header_sequence_confidence",
    "header_region",
    "pixel_region",
    "pixel_region_p",
    "pixel_sequence_hint",
    "pixel_hint_score",
    "pixel_hint_runner_up",
    "pixel_source",
    "status",
)
#: ``status`` values: what was looked at and what came of it.
HINT_STATUSES = ("hint", "unsure", "not_brain", "region_only", "unreadable")


def pixels_unavailable() -> str | None:
    """Why the image model cannot run here, or None when it can."""
    from importlib.util import find_spec

    missing = [name for name in ("open_clip", "torch") if find_spec(name) is None]
    if missing:
        return (
            "the image model is not installed here (missing "
            + ", ".join(missing)
            + "; it ships with the `pixels` extra, which the medmcp-cohort image includes)"
        )
    return None


def wants_sequence_hint(row: dict[str, str]) -> bool:
    """An MR image series whose header sequence is ``unknown`` or low-confidence."""
    if row.get("modality", "") not in ("MR", ""):
        return False
    if row.get("object_kind", "image") not in ("image", ""):
        return False
    if row.get("is_localizer", "").lower() == "true":
        return False
    return row.get("sequence", "") == "unknown" or row.get("sequence_confidence", "") == "low"


def hint_text(hint: dict[str, object]) -> str:
    """One line for a person: header value first, then what the pixels suggest."""
    header = str(hint.get("header_sequence", "") or "unknown")
    if str(hint.get("header_sequence_confidence", "")) == "low" and header != "unknown":
        header += " (low confidence)"
    parts = [f"header: {header}"]
    sequence = str(hint.get("pixel_sequence_hint", "") or "")
    if sequence:
        parts.append(
            f"pixels suggest {sequence} ({float(str(hint.get('pixel_hint_score') or 0)):.2f}), "
            "unverified"
        )
    region = str(hint.get("pixel_region", "") or "")
    if region and not str(hint.get("header_region", "") or ""):
        parts.append(
            f"no body region in the header; pixels suggest {region} "
            f"({float(str(hint.get('pixel_region_p') or 0)):.2f}), unverified"
        )
    return "; ".join(parts)


def second_opinion(
    rows: Sequence[dict[str, str]], classifier: RegionClassifier | None = None
) -> list[dict[str, object]]:
    """Pixel hints for the rows that need one; the header values stay as they are.

    A row is looked at when its sequence is ``unknown`` or low-confidence (an MR
    image) or when neither header nor name states a body region. The body region
    is guessed whenever the header states none. The sequence hint is computed only
    for brain MR (header region head, or the image confidently head) and names
    T1, T2 or FLAIR only, at or above :data:`SEQUENCE_HINT_MIN_P`; a DWI, ADC,
    STIR or PD look, or a lower probability, gives no hint (``unsure``).

    Returns:
        One record per looked-at row, columns :data:`PIXEL_HINT_COLUMNS`.
    """
    from medmcp_cohort.engine.dataset_check import stated_region

    clf: RegionClassifier | None = classifier
    out: list[dict[str, object]] = []
    for row in rows:
        stated = stated_region(row) or ""
        want_sequence = wants_sequence_hint(row)
        if not want_sequence and stated:
            continue
        record: dict[str, object] = dict.fromkeys(PIXEL_HINT_COLUMNS, "")
        record.update(
            series_uid=row.get("series_uid", ""),
            path=row.get("path", ""),
            subject_id=row.get("subject_id", ""),
            session_id=row.get("session_id", ""),
            series_description=row.get("series_description", ""),
            header_sequence=row.get("sequence", ""),
            header_sequence_confidence=row.get("sequence_confidence", ""),
            header_region=stated,
            pixel_source=PIXEL_SOURCE,
        )
        arrays = series_thumbnails(
            row.get("path", ""), row.get("input_kind", ""), row.get("series_uid", "")
        )
        if not arrays:
            record["status"] = "unreadable"
            out.append(record)
            continue
        if clf is None:
            clf = RegionClassifier()
        modality = row.get("modality", "")
        region, probs = clf.region_and_sequence([to_rgb(a, modality) for a in arrays], modality)
        record["pixel_region_p"] = region.probability
        if region.probability >= CONFIDENT:
            record["pixel_region"] = region.region
        brain = stated == "head" or (region.region == "head" and region.probability >= CONFIDENT)
        if not want_sequence:
            record["status"] = "region_only"
        elif not brain:
            record["status"] = "not_brain"
        else:
            ranked = sorted(probs.items(), key=lambda item: -item[1])
            top, score = ranked[0]
            record["pixel_hint_score"] = round(score, 3)
            record["pixel_hint_runner_up"] = f"{ranked[1][0]} ({ranked[1][1]:.2f})"
            if top in HINT_SEQUENCES and score >= SEQUENCE_HINT_MIN_P:
                record["pixel_sequence_hint"] = top
                record["status"] = "hint"
            else:
                record["status"] = "unsure"
        out.append(record)
    return out
