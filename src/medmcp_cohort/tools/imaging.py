"""Tool: derive a lesion-volume biomarker table from segmentation masks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from medmcp_cohort import _outputs
from medmcp_cohort.engine.derivatives import derivative_source_stem
from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning

_MAX_PREVIEW = 5
#: Lesion masks under MedMCP's file convention (any method: lstai, flames, ...),
#: beside their FLAIR: ``<stem>_label-lesion_desc-<method>_mask.nii.gz``.
CONVENTION_MASK_GLOBS: tuple[str, ...] = (
    "*_label-lesion_desc-*_mask.nii.gz",
    "*_label-lesion_desc-*_mask.nii",
)
#: The names medmcp-neuro-ms gave its lesion masks before the convention.
LEGACY_MASK_GLOBS: tuple[str, ...] = ("*_seg-lst.nii.gz", "*_seg-flames.nii.gz")
#: Image files a mask can be; a glob that also matches sidecars or tables keeps these.
_MASK_SUFFIXES = (".nii.gz", ".nii")
_SESSION_SOURCE: dict[str, Callable[[Path], str]] = {
    "name": lambda p: p.name,
    "parent": lambda p: p.parent.name,
    "path": str,
}


def _masks(root: Path, pattern: str) -> list[Path]:
    """The ``.nii``/``.nii.gz`` files under *root* matching *pattern* (no sidecars)."""
    return sorted(p for p in root.rglob(pattern) if p.name.lower().endswith(_MASK_SUFFIXES))


def _find_masks(root: Path, mask_glob: str | None) -> tuple[list[Path], str]:
    """The masks and the glob that found them; the convention's names by default."""
    if mask_glob:
        found = _masks(root, mask_glob)
        if not found:
            raise FileNotFoundError(f"no masks under {root} matching {mask_glob!r}")
        return found, mask_glob
    for globs in (CONVENTION_MASK_GLOBS, LEGACY_MASK_GLOBS):
        found = sorted({p for pattern in globs for p in _masks(root, pattern)})
        if found:
            return found, " | ".join(globs)
    raise FileNotFoundError(
        f"no lesion masks under {root} named *_label-lesion_desc-<method>_mask.nii.gz "
        "(or *_seg-lst / *_seg-flames); pass mask_glob for masks named otherwise"
    )


def _mask_stem(path: Path) -> str:
    """The id part of a mask's file name.

    A mask named by MedMCP's convention gives the stem of its source
    (``sub-01_FLAIR`` for ``sub-01_FLAIR_label-lesion_desc-lstai_mask.nii.gz``); any other
    keeps ``Path.stem`` as before (``1-LesionSeg-Flair.nii`` for ``.nii.gz``).
    """
    return derivative_source_stem(_outputs.split_extension(path.name)[0]) or path.stem


class LesionVolumeResult(NoticeField):
    """Result of extracting lesion volumes from a directory of masks.

    Attributes:
        table_path: Absolute path to the written biomarker CSV.
        sidecar_path: Its ``.json`` sidecar (the masks read, glob, threshold).
        mask_glob: The glob that found the masks (the default's, when none was
            given).
        n_rows: Number of masks processed (subject-sessions when longitudinal).
        n_subjects: Number of distinct subjects.
        longitudinal: True when a per-session column was produced.
        id_column: Name of the subject-id column in the table.
        columns: Columns in the biomarker table.
        preview: First few rows as id(-session) -> volume_ml, for a sanity check.
        _render: Mandatory display instructions for this result.
    """

    table_path: str
    sidecar_path: str | None
    mask_glob: str
    n_rows: int
    n_subjects: int
    longitudinal: bool
    id_column: str
    columns: list[str]
    preview: dict[str, float]
    _render: str


def extract_lesion_volume(
    masks_dir: Path,
    output_dir: Path | None = None,
    mask_glob: str | None = None,
    id_from: Literal["parent", "stem"] = "parent",
    threshold: float = 0.0,
    session_pattern: str | None = None,
    session_from: Literal["name", "parent", "path"] = "name",
    subject_pattern: str | None = None,
) -> LesionVolumeResult:
    r"""Compute lesion volume (mL) and count per subject (or subject-session) from masks.

    Discovers masks under ``masks_dir`` matching ``mask_glob`` (recursively) and
    derives each subject's id from the path. For **longitudinal** data with
    several masks per subject, pass ``session_pattern`` to extract the timepoint;
    the output then has one row per subject-session. Without it, two masks for the
    same subject is an explicit error (so the wrong mask is never silently chosen)
    that tells you to supply a session pattern.

    Args:
        masks_dir: Absolute path to the directory tree containing masks.
        output_dir: Optional; leave it out. Folder for
            ``<masks_dir name>_lesion_volumes.csv``, by default
            ``results/medmcp/cohort/`` in the workspace. A folder given is used as
            it is.
        mask_glob: Recursive glob selecting the lesion masks (e.g.
            ``"*LesionSeg-Flair.nii"``). Leave it out for the masks MedMCP's
            segmentation tools wrote beside each FLAIR
            (``*_label-lesion_desc-<method>_mask.nii.gz``; their older names
            ``*_seg-lst.nii.gz`` / ``*_seg-flames.nii.gz`` when there are none).
            With two methods' masks in one folder, name one:
            ``"*_label-lesion_desc-lstai_mask.nii.gz"``. Only ``.nii``/``.nii.gz``
            files it matches are read (not sidecars).
        id_from: Derive the subject id from the mask's ``"parent"`` folder name
            (default) or its file ``"stem"`` (ignored if ``subject_pattern`` set);
            for a mask named by the convention, the stem of the image it was
            made from (``sub-01`` for ``sub-01_label-lesion_desc-lstai_mask.nii.gz``).
        threshold: Voxel value above which a voxel counts as lesion (default 0).
        session_pattern: Optional regex with a named ``session`` group (e.g.
            ``r"study(?P<session>\d+)"``, ``r"ses-(?P<session>\w+)"``). Enables
            longitudinal (one row per subject-session).
        session_from: Where to read the session from — the file ``"name"``
            (default), the ``"parent"`` folder, or the full ``"path"``.
        subject_pattern: Optional regex override for the subject id (applied to
            the full path), for non-standard layouts.

    Returns:
        A :class:`LesionVolumeResult` describing the written biomarker table.

    Raises:
        FileNotFoundError: If no masks match ``mask_glob``.
        ValueError: If a session pattern matches nothing, or two masks collide on
            (subject) / (subject, session).
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    import pandas as pd

    from medmcp_cohort.engine import lesion_volume_ml, parse_session, save_table
    from medmcp_cohort.engine.identifiers import pattern_normalizer

    root = Path(masks_dir)
    matches, mask_glob = _find_masks(root, mask_glob)

    longitudinal = session_pattern is not None
    extract_subject = pattern_normalizer(subject_pattern) if subject_pattern else None
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str | None]] = set()
    for path in matches:
        subject = (
            extract_subject(str(path))
            if extract_subject
            else (path.parent.name if id_from == "parent" else _mask_stem(path))
        )
        if subject is None:
            raise ValueError(f"subject_pattern matched nothing in {path}")
        session = (
            parse_session(_SESSION_SOURCE[session_from](path), pattern=session_pattern)
            if longitudinal
            else None
        )
        if longitudinal and session is None:
            raise ValueError(f"session_pattern matched nothing in {path.name!r}")
        key = (subject, session)
        if key in seen:
            hint = "refine the glob" if not longitudinal else "check session_pattern"
            raise ValueError(
                f"two masks collide on {key!r} ({hint}); for longitudinal data pass "
                "session_pattern so each timepoint is a separate row"
            )
        seen.add(key)
        volume_ml, n_lesions = lesion_volume_ml(path, threshold=threshold)
        row: dict[str, object] = {
            "subject_id": subject,
            "lesion_volume_ml": volume_ml,
            "n_lesions": n_lesions,
        }
        if longitudinal:
            row["session"] = session
        rows.append(row)

    sort_cols = ["subject_id", "session"] if longitudinal else ["subject_id"]
    table = pd.DataFrame(rows).sort_values(sort_cols).reset_index(drop=True)
    dest = save_table(
        table,
        _files.output_path(f"{_files.stem(root)}_lesion_volumes", ".csv", output_dir=output_dir),
    )
    sidecar = _files.sidecar(
        dest,
        tool="extract_lesion_volume",
        sources=matches,
        parameters={
            "masks_dir": str(root.resolve()),
            "mask_glob": mask_glob,
            "id_from": id_from,
            "threshold": threshold,
            "session_pattern": session_pattern,
            "session_from": session_from,
            "subject_pattern": subject_pattern,
        },
    )

    preview: dict[str, float] = {}
    for record in table.head(_MAX_PREVIEW).to_dict("records"):
        label = (
            f"{record['subject_id']}|{record['session']}"
            if longitudinal
            else str(record["subject_id"])
        )
        preview[label] = round(float(record["lesion_volume_ml"]), 3)

    reply = LesionVolumeResult(
        table_path=str(dest),
        sidecar_path=sidecar,
        mask_glob=mask_glob,
        n_rows=int(table.shape[0]),
        n_subjects=int(table["subject_id"].nunique()),
        longitudinal=longitudinal,
        id_column="subject_id",
        columns=list(table.columns),
        preview=preview,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report n_rows, n_subjects, whether it is longitudinal, the columns, and "
            "table_path. You may show the preview volumes as a sanity check.\n"
            "NEXT ACTION: merge onto the clinical cohort with merge_biomarkers "
            "(id_column='subject_id'; pass session_column='session' if longitudinal), "
            "then export_cohort (no scans_dir) and correlate lesion_volume_ml with the "
            "clinical score using medmcp-stats correlate on its clinical_path."
        ),
    )
    announce(reply, data_folder_warning(output_dir, [masks_dir]))
    return reply
