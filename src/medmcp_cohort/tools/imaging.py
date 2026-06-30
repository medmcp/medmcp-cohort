"""Tool: derive a lesion-volume biomarker table from segmentation masks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict

from medmcp_cohort.engine import extract_lesion_volumes
from medmcp_cohort.engine.anndata_io import save_table

_MAX_PREVIEW = 5


class LesionVolumeResult(TypedDict):
    """Result of extracting lesion volumes from a directory of masks.

    Attributes:
        table_path: Absolute path to the written biomarker CSV.
        n_subjects: Number of masks processed (one per subject).
        id_column: Name of the subject-id column in the table.
        columns: Columns in the biomarker table.
        preview: First few rows as id -> volume_ml, for a sanity check.
        _render: Mandatory display instructions for this result.
    """

    table_path: str
    n_subjects: int
    id_column: str
    columns: list[str]
    preview: dict[str, float]
    _render: str


def extract_lesion_volume(
    masks_dir: Path,
    output_dir: Path,
    mask_glob: str,
    id_from: Literal["parent", "stem"] = "parent",
    threshold: float = 0.0,
) -> LesionVolumeResult:
    """Compute per-subject lesion volume (mL) and count from NIfTI masks.

    Discovers masks under ``masks_dir`` matching ``mask_glob`` (recursively),
    derives each subject's id from the file path, and writes a biomarker table
    ready for ``merge_biomarkers``. The glob must select exactly one mask per
    subject; ambiguous matches are an explicit error so the wrong mask is never
    silently chosen.

    Args:
        masks_dir: Absolute path to the directory tree containing masks.
        output_dir: Workspace directory for the output CSV. Writing outside it is
            not permitted.
        mask_glob: Recursive glob selecting the lesion masks (e.g.
            ``"*LesionSeg-Flair.nii"``). Inspect the data and pass a pattern that
            matches one mask per subject.
        id_from: Derive the subject id from the mask's ``"parent"`` folder name
            (default) or its file ``"stem"``.
        threshold: Voxel value above which a voxel counts as lesion (default 0).

    Returns:
        A :class:`LesionVolumeResult` describing the written biomarker table.

    Raises:
        FileNotFoundError: If no masks match ``mask_glob``.
        ValueError: If two masks resolve to the same subject id (refine the glob).
    """
    root = Path(masks_dir)
    matches = sorted(root.rglob(mask_glob))
    if not matches:
        raise FileNotFoundError(f"no masks under {root} matching {mask_glob!r}")

    masks: dict[str, Path] = {}
    for path in matches:
        subject_id = path.parent.name if id_from == "parent" else path.stem
        if subject_id in masks:
            raise ValueError(
                f"glob {mask_glob!r} matched multiple masks for id {subject_id!r} "
                f"({masks[subject_id].name}, {path.name}); refine the pattern"
            )
        masks[subject_id] = path

    table = extract_lesion_volumes(masks, threshold=threshold)
    dest = save_table(table, Path(output_dir) / "lesion_volumes.csv")
    preview = {
        str(row.subject_id): round(float(row.lesion_volume_ml), 3)
        for row in table.head(_MAX_PREVIEW).itertuples()
    }
    return LesionVolumeResult(
        table_path=str(dest),
        n_subjects=int(table.shape[0]),
        id_column="subject_id",
        columns=list(table.columns),
        preview=preview,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report n_subjects, the columns, and the table_path. You may show the "
            "preview volumes as a sanity check.\n"
            "NEXT ACTION: merge this table onto the clinical cohort with "
            "merge_biomarkers (id_column='subject_id'), then correlate "
            "lesion_volume_ml with the clinical score."
        ),
    )
