"""Header-only readers for MetaImage (``.mha`` / ``.mhd``) and NRRD (``.nrrd`` / ``.nhdr``).

Both formats start with a plain-text header that holds the size, spacing,
origin and axis directions; the pixel data follows (or lies in a separate
file). Only the header is read, never the pixels, so no imaging library is
needed. Geometry is returned as a NIfTI-style RAS affine so the plane rules
used for NIfTI apply unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

#: File suffixes read by :func:`read_volume_header`.
VOLUME_SUFFIXES: Final = (".mha", ".mhd", ".nrrd", ".nhdr")
#: A header longer than this is not a header.
_MAX_HEADER_BYTES: Final = 64 * 1024
_LPS_TO_RAS: Final = np.diag([-1.0, -1.0, 1.0])
_NRRD_VECTOR = re.compile(r"\(([^)]*)\)|none", re.IGNORECASE)


@dataclass(frozen=True)
class VolumeHeader:
    """Geometry of a volume read from its header.

    Attributes:
        shape: Voxels per axis (3 or more values).
        zooms: Voxel size per spatial axis, mm.
        affine: 4 x 4 voxel-to-RAS affine.
        kind: ``metaimage`` or ``nrrd``.
        element_type: The pixel type as written (``MET_SHORT``, ``short`` ...).
    """

    shape: tuple[int, ...]
    zooms: tuple[float, ...]
    affine: np.ndarray
    kind: str
    element_type: str


def is_volume_file(name: str) -> bool:
    """Whether *name* is a MetaImage or NRRD header (case-insensitive)."""
    return name.lower().endswith(VOLUME_SUFFIXES)


def strip_volume_suffix(name: str) -> str:
    """``1_t1.mha`` -> ``1_t1``."""
    lower = name.lower()
    for suffix in VOLUME_SUFFIXES:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _header_lines(path: Path, *, stop_blank: bool, stop_key: str) -> list[str]:
    with path.open("rb") as handle:
        raw = handle.read(_MAX_HEADER_BYTES)
    lines: list[str] = []
    for line in raw.split(b"\n"):
        text = line.decode("latin-1").rstrip("\r")
        if stop_blank and not text.strip():
            break
        lines.append(text)
        if stop_key and text.split("=", 1)[0].strip() == stop_key:
            break
    return lines


def _floats(text: str) -> list[float]:
    return [float(part) for part in text.replace(",", " ").split()]


def _affine(directions: np.ndarray, spacing: list[float], origin: list[float]) -> np.ndarray:
    """RAS affine from LPS axis directions (rows: one unit vector per axis)."""
    affine = np.eye(4)
    affine[:3, :3] = _LPS_TO_RAS @ (directions.T * np.asarray(spacing))
    affine[:3, 3] = _LPS_TO_RAS @ np.asarray(origin)
    return affine


def _metaimage(path: Path) -> VolumeHeader:
    fields: dict[str, str] = {}
    for line in _header_lines(path, stop_blank=False, stop_key="ElementDataFile"):
        key, sep, value = line.partition("=")
        if sep:
            fields[key.strip()] = value.strip()
    if "DimSize" not in fields:
        raise ValueError("not a MetaImage header (no DimSize)")
    shape = tuple(int(v) for v in _floats(fields["DimSize"]))
    n = int(fields.get("NDims", len(shape)))
    spacing = _floats(fields.get("ElementSpacing") or fields.get("ElementSize") or "")
    spacing = (spacing + [1.0] * n)[:n]
    origin = _floats(fields.get("Offset") or fields.get("Origin") or fields.get("Position") or "")
    origin = (origin + [0.0] * 3)[:3]
    matrix = _floats(
        fields.get("TransformMatrix") or fields.get("Rotation") or fields.get("Orientation") or ""
    )
    directions = (
        np.asarray(matrix, dtype=float).reshape(n, n)[:3, :3]
        if len(matrix) == n * n and n >= 3
        else np.eye(3)
    )
    return VolumeHeader(
        shape,
        tuple(spacing[:3]),
        _affine(directions, spacing[:3], origin),
        "metaimage",
        fields.get("ElementType", ""),
    )


def _nrrd(path: Path) -> VolumeHeader:
    lines = _header_lines(path, stop_blank=True, stop_key="")
    if not lines or not lines[0].startswith("NRRD"):
        raise ValueError("not an NRRD header (no NRRD magic)")
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if sep and not value.startswith("="):
            fields[key.strip().lower()] = value.strip()
    shape = tuple(int(v) for v in _floats(fields.get("sizes", "")))
    if len(shape) < 2:
        raise ValueError("NRRD header without sizes")
    space = fields.get("space", "").lower()
    tokens = [m.group(1) for m in _NRRD_VECTOR.finditer(fields.get("space directions", ""))]
    spatial = [i for i, token in enumerate(tokens) if token is not None][:3]
    if len(spatial) == 3:
        axes = np.asarray([_floats(tokens[i] or "")[:3] for i in spatial], dtype=float)
        spacing = [float(np.linalg.norm(axis)) or 1.0 for axis in axes]
        directions = axes / np.asarray(spacing)[:, None]
        rest = [shape[i] for i in range(len(shape)) if i not in spatial]
        spatial_shape = tuple(shape[i] for i in spatial if i < len(shape)) + tuple(rest)
    else:
        spacing = ([v for v in _floats(fields.get("spacings", "").replace("nan", ""))] + [1.0] * 3)[
            :3
        ]
        directions = np.eye(3)
        spatial_shape = shape
    origin = (_floats(fields.get("space origin", "").strip("()")) + [0.0] * 3)[:3]
    affine = _affine(directions, spacing, origin)
    if space.startswith(("right-anterior", "ras", "scanner-xyz")):
        # Already RAS: undo the LPS flip applied by _affine.
        affine[:3, :] = _LPS_TO_RAS @ affine[:3, :]
    return VolumeHeader(spatial_shape, tuple(spacing), affine, "nrrd", fields.get("type", ""))


def read_volume_header(path: Path) -> VolumeHeader:
    """Read the geometry of a MetaImage or NRRD file from its text header.

    Args:
        path: An ``.mha``, ``.mhd``, ``.nrrd`` or ``.nhdr`` file.

    Returns:
        The :class:`VolumeHeader`.

    Raises:
        ValueError: If the header is not one of these formats or lacks the size.
        OSError: If the file cannot be read.
    """
    lower = path.name.lower()
    if lower.endswith((".mha", ".mhd")):
        return _metaimage(path)
    return _nrrd(path)
