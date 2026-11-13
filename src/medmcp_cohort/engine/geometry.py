"""Acquisition plane from image geometry.

The plane is the anatomical axis the slice normal points along: left-right gives
sagittal slices, front-back coronal, head-foot axial. It is computed from the
DICOM ``ImageOrientationPatient`` (tag or JSON sidecar) or, failing that, from
the NIfTI affine and voxel spacing. Axis codes such as ``RAS`` do not encode the
acquisition plane and are not used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

Plane = Literal["axial", "coronal", "sagittal", "oblique", "mixed", "unknown"]

#: A slice normal further than this from every anatomical axis is ``oblique``.
OBLIQUE_ABOVE_DEG: Final = 30.0
#: The thickest voxel axis must exceed the next one by this factor to count as
#: the slice direction; below it the volume is treated as isotropic 3D.
ANISOTROPY_RATIO: Final = 1.25

# Index of the dominant patient axis (x = left-right, y = front-back,
# z = head-foot; the same for DICOM LPS and NIfTI RAS) -> plane.
_PLANES: Final[tuple[Plane, Plane, Plane]] = ("sagittal", "coronal", "axial")
_AXIS_NAMES: Final = ("left-right", "front-back", "head-foot")


@dataclass(frozen=True)
class PlaneResult:
    """Acquisition plane with the geometry behind it.

    Attributes:
        plane: ``axial``, ``coronal``, ``sagittal``, ``oblique`` or ``unknown``.
        obliquity_deg: Angle between the slice normal and the nearest anatomical
            axis, or None when there is no orientation information.
        evidence: How the plane was derived.
        nearest: The anatomical plane nearest to the slice normal; equals
            ``plane`` except for ``oblique`` slices, where it names the axis the
            slices are tilted from.
        is_3d: True for an isotropic volume without a slice direction, otherwise
            None (the geometry alone does not say 2D or 3D).
    """

    plane: Plane
    obliquity_deg: float | None
    evidence: str
    is_3d: bool | None = None
    nearest: Plane = "unknown"


def _from_normal(normal: np.ndarray, source: str) -> PlaneResult:
    """Name the plane for a slice normal in patient coordinates."""
    length = float(np.linalg.norm(normal))
    if not np.isfinite(length) or length == 0.0:
        return PlaneResult("unknown", None, f"{source}: degenerate orientation")
    axis = int(np.argmax(np.abs(normal)))
    cosine = min(1.0, float(abs(normal[axis])) / length)
    angle = round(float(np.degrees(np.arccos(cosine))), 1)
    nearest = _PLANES[axis]
    if angle > OBLIQUE_ABOVE_DEG:
        return PlaneResult(
            "oblique",
            angle,
            f"slice normal {angle}° from the {_AXIS_NAMES[axis]} axis ({source}); nearest "
            f"plane {nearest}, above {OBLIQUE_ABOVE_DEG:g}° is reported as oblique",
            nearest=nearest,
        )
    return PlaneResult(
        nearest,
        angle,
        f"slice normal {angle}° from the {_AXIS_NAMES[axis]} axis ({source})",
        nearest=nearest,
    )


def plane_from_iop(
    iop: Sequence[float] | None, source: str = "ImageOrientationPatient"
) -> PlaneResult:
    """Derive the plane from the six ImageOrientationPatient direction cosines.

    Args:
        iop: Row and column direction cosines (six numbers), or None.
        source: Where the values came from, quoted in the evidence.

    Returns:
        The plane; ``unknown`` when *iop* is missing or malformed.
    """
    if iop is None or len(iop) != 6:
        return PlaneResult("unknown", None, "no image orientation in the header")
    try:
        values = np.asarray([float(v) for v in iop], dtype=float)
    except (TypeError, ValueError):
        return PlaneResult("unknown", None, f"{source} is not numeric")
    return _from_normal(np.cross(values[:3], values[3:]), source)


def plane_from_affine(affine: np.ndarray, shape: Sequence[int]) -> PlaneResult:
    """Derive the plane from a NIfTI affine when no DICOM orientation is known.

    The slice direction is the voxel axis with clearly the largest spacing (or the
    only axis with a single voxel). A near-isotropic volume has no slice direction:
    its plane is ``unknown`` and it is flagged as 3D.

    Args:
        affine: The 4x4 voxel-to-world affine.
        shape: The image shape (at least three dimensions are used).

    Returns:
        The plane, its obliquity and the evidence.
    """
    if len(shape) < 3:
        return PlaneResult("unknown", None, f"image has {len(shape)} dimensions")
    directions = np.asarray(affine, dtype=float)[:3, :3]
    spacing = np.linalg.norm(directions, axis=0)
    if not np.all(np.isfinite(spacing)) or np.any(spacing == 0):
        return PlaneResult("unknown", None, "NIfTI affine is degenerate")
    single = [axis for axis in range(3) if shape[axis] == 1]
    order = np.argsort(spacing)
    if len(single) == 1:
        slice_axis = single[0]
        reason = "single-slice axis"
    elif spacing[order[2]] >= ANISOTROPY_RATIO * spacing[order[1]]:
        slice_axis = int(order[2])
        reason = "thickest voxel axis"
    else:
        return PlaneResult("unknown", None, "3D isotropic, no orientation metadata", is_3d=True)
    sizes = " x ".join(f"{value:.3g}" for value in spacing)
    return _from_normal(directions[:, slice_axis], f"NIfTI affine, {reason}, voxels {sizes} mm")
