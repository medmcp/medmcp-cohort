"""Full reads of indexed image files, for what a header cannot show.

``build_series_index`` reads headers only and catches what is cheap to catch: a
DICOM file cut inside its PixelData or an image storage class without any, a
``.nii`` shorter than its header promises, a ``.nii.gz`` whose gzip trailer
records the wrong size, invalid NIfTI scaling and a degenerate affine. Two
things need every byte read, and are checked here only when asked for
(``check_dataset(deep_check=True)``):

- a ``.nii.gz`` whose compressed stream is damaged although its trailer
  survived (a wrong CRC, a corrupt block): only decompressing it to the end
  shows that;
- NaN or infinite voxel values in floating-point NIfTI data.

Every NIfTI file in the index is streamed once in chunks (memory stays
bounded). DICOM pixel data is not decoded: uncompressed pixel data is already
checked against its header at index time, and decoding compressed transfer
syntaxes needs codecs this stack does not install. MetaImage and NRRD files are
not read either.
"""

from __future__ import annotations

import gzip
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import nibabel as nib
import numpy as np
import pandas as pd

#: Bytes decompressed and inspected at a time.
_CHUNK_BYTES: Final = 1 << 24


@dataclass(frozen=True)
class DeepFinding:
    """One problem a full read found.

    Attributes:
        kind: ``damaged_file`` (the data cannot be read to the end) or
            ``non_finite_voxels`` (NaN or infinite values).
        path: The file.
        what: What was found, in words.
        value: The count or error behind it.
    """

    kind: str
    path: str
    what: str
    value: str


def _nifti_paths(frame: pd.DataFrame) -> list[Path]:
    paths = [str(path) for path in frame["path"]]
    return [
        Path(path) for path in dict.fromkeys(paths) if path.lower().endswith((".nii", ".nii.gz"))
    ]


def read_nifti_fully(path: Path) -> list[DeepFinding]:
    """Stream one NIfTI file's voxel data to the end; report damage and non-finite values."""
    try:
        image = cast("nib.Nifti1Image", nib.load(str(path)))
        offset = int(getattr(image.dataobj, "offset"))  # noqa: B009  # kept on the proxy
        dtype = np.dtype(image.header.get_data_dtype())
        expected = int(np.prod(np.asarray(image.shape, dtype=np.int64))) * dtype.itemsize
    except Exception as exc:  # unreadable headers are reported by the index already
        return [
            DeepFinding("damaged_file", str(path), f"header unreadable ({exc})", type(exc).__name__)
        ]
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    floating = dtype.kind in "fc" and dtype.fields is None
    step = max(dtype.itemsize, _CHUNK_BYTES - _CHUNK_BYTES % dtype.itemsize)
    seen = 0
    non_finite = 0
    try:
        with opener(path, "rb") as handle:
            skipped = len(handle.read(offset))
            while seen < expected:
                chunk = handle.read(min(step, expected - seen))
                if not chunk:
                    break
                seen += len(chunk)
                if floating:
                    usable = len(chunk) - len(chunk) % dtype.itemsize
                    values = np.frombuffer(chunk[:usable], dtype=dtype)
                    non_finite += int(np.count_nonzero(~np.isfinite(values)))
            while handle.read(_CHUNK_BYTES):
                pass  # read to the end: gzip checks the CRC and length only there
    except (OSError, EOFError, zlib.error) as exc:  # gzip.BadGzipFile is an OSError
        return [
            DeepFinding(
                "damaged_file",
                str(path),
                f"the file cannot be read to the end: {exc}",
                type(exc).__name__,
            )
        ]
    findings: list[DeepFinding] = []
    if skipped < offset or seen < expected:
        findings.append(
            DeepFinding(
                "damaged_file",
                str(path),
                f"voxel data short: {seen} of {expected} bytes after the header",
                f"{seen}/{expected}",
            )
        )
    if non_finite:
        findings.append(
            DeepFinding(
                "non_finite_voxels",
                str(path),
                f"{non_finite} NaN or infinite voxel values",
                str(non_finite),
            )
        )
    return findings


def deep_check(frame: pd.DataFrame) -> list[DeepFinding]:
    """Read every NIfTI file of an index fully (see the module docstring)."""
    findings: list[DeepFinding] = []
    for path in _nifti_paths(frame):
        findings.extend(read_nifti_fully(path))
    return findings
