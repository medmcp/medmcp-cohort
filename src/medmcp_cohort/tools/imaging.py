"""Tool: derive a lesion-volume biomarker table from segmentation masks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypedDict

_MAX_PREVIEW = 5
_SESSION_SOURCE: dict[str, Callable[[Path], str]] = {
    "name": lambda p: p.name,
    "parent": lambda p: p.parent.name,
    "path": str,
}


class LesionVolumeResult(TypedDict):
    """Result of extracting lesion volumes from a directory of masks.

    Attributes:
        table_path: Absolute path to the written biomarker CSV.
        n_rows: Number of masks processed (subject-sessions when longitudinal).
        n_subjects: Number of distinct subjects.
        longitudinal: True when a per-session column was produced.
        id_column: Name of the subject-id column in the table.
        columns: Columns in the biomarker table.
        preview: First few rows as id(-session) -> volume_ml, for a sanity check.
        _render: Mandatory display instructions for this result.
    """

    table_path: str
    n_rows: int
    n_subjects: int
    longitudinal: bool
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
        output_dir: Workspace directory for the output CSV. Writing outside it is
            not permitted.
        mask_glob: Recursive glob selecting the lesion masks (e.g.
            ``"*LesionSeg-Flair.nii"``).
        id_from: Derive the subject id from the mask's ``"parent"`` folder name
            (default) or its file ``"stem"`` (ignored if ``subject_pattern`` set).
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
    # Imported here, not at module scope: this pulls in ehrapy/anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    import pandas as pd

    from medmcp_cohort.engine import lesion_volume_ml, parse_session, save_table
    from medmcp_cohort.engine.identifiers import pattern_normalizer

    root = Path(masks_dir)
    matches = sorted(root.rglob(mask_glob))
    if not matches:
        raise FileNotFoundError(f"no masks under {root} matching {mask_glob!r}")

    longitudinal = session_pattern is not None
    extract_subject = pattern_normalizer(subject_pattern) if subject_pattern else None
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str | None]] = set()
    for path in matches:
        subject = (
            extract_subject(str(path))
            if extract_subject
            else (path.parent.name if id_from == "parent" else path.stem)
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
    dest = save_table(table, Path(output_dir) / "lesion_volumes.csv")

    preview: dict[str, float] = {}
    for record in table.head(_MAX_PREVIEW).to_dict("records"):
        label = (
            f"{record['subject_id']}|{record['session']}"
            if longitudinal
            else str(record["subject_id"])
        )
        preview[label] = round(float(record["lesion_volume_ml"]), 3)

    return LesionVolumeResult(
        table_path=str(dest),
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
