"""Materialize a cohort as a directory: filtered clinical table + imaging files.

After ``define_cohort`` filters the cohort, this writes the *filtered* clinical CSV
(only the cohort's rows) and copies the matching imaging folders — resolved by
subject (and session, for longitudinal) — into a new directory. So "make a cohort
of X and copy them into a folder" is a tool call, not hand-written file shuffling.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import anndata as ad
import pandas as pd

from medmcp_cohort.engine.identifiers import resolve_id_mapping

CopyMode = Literal["copy", "symlink"]


@dataclass
class ExportReport:
    """Diagnostics for a cohort export.

    Attributes:
        clinical_path: Path to the written filtered clinical CSV.
        n_rows: Rows in the filtered clinical table.
        copied: Imaging folders placed (subject or ``subject/session``).
        missing: Cohort subjects/sessions with no matching imaging folder.
    """

    clinical_path: str
    n_rows: int
    copied: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def _place(src: Path, dst: Path, mode: CopyMode) -> None:
    """Copy or symlink a source directory to ``dst`` (skip if it already exists)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if mode == "symlink":
        dst.symlink_to(src)
    else:
        shutil.copytree(src, dst)


def export_cohort(
    adata: ad.AnnData,
    output_dir: str | Path,
    *,
    scans_dir: str | Path | None = None,
    copy_mode: CopyMode = "copy",
    clinical_name: str = "clinical.csv",
) -> ExportReport:
    """Write the filtered clinical CSV and copy matching imaging folders.

    Args:
        adata: The (already filtered) cohort.
        output_dir: Destination directory.
        scans_dir: Optional imaging tree (``<subject>/`` or ``<subject>/<session>/``
            folders). When given, the matching folders are placed in ``output_dir``.
        copy_mode: ``"copy"`` (portable) or ``"symlink"`` (no duplication).
        clinical_name: File name of the clinical CSV in ``output_dir``.

    Returns:
        An :class:`ExportReport`.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    obs = cast("pd.DataFrame", adata.obs)
    subject_col = adata.uns.get("subject_col")
    session_col = adata.uns.get("session_col")

    clinical_path = out / clinical_name
    obs.to_csv(clinical_path, index=not subject_col)  # subject lives in a column when longitudinal
    report = ExportReport(clinical_path=str(clinical_path), n_rows=int(adata.n_obs))
    if scans_dir is None:
        return report

    scans = Path(scans_dir)
    folders = sorted(p.name for p in scans.iterdir() if p.is_dir())

    if subject_col and session_col:
        subjects = obs[str(subject_col)].astype(str)
        sessions = obs[str(session_col)].astype(str)
        subject_to_folder = resolve_id_mapping(subjects.unique().tolist(), folders).mapping
        session_names = sorted(
            {sub.name for f in folders for sub in (scans / f).iterdir() if sub.is_dir()}
        )
        session_to_folder = resolve_id_mapping(sessions.unique().tolist(), session_names).mapping
        seen: set[tuple[str, str]] = set()
        for subject, session in zip(subjects, sessions, strict=True):
            folder = subject_to_folder.get(subject)
            sub_folder = session_to_folder.get(session)
            if folder is None or sub_folder is None:
                report.missing.append(f"{subject}|{session}")
                continue
            src = scans / folder / sub_folder
            if not src.is_dir():
                report.missing.append(f"{subject}|{session}")
                continue
            if (folder, sub_folder) in seen:
                continue
            seen.add((folder, sub_folder))
            _place(src, out / folder / sub_folder, copy_mode)
            report.copied.append(f"{folder}/{sub_folder}")
    else:
        subject_to_folder = resolve_id_mapping([str(n) for n in adata.obs_names], folders).mapping
        for subject in (str(n) for n in adata.obs_names):
            folder = subject_to_folder.get(subject)
            if folder is None:
                report.missing.append(subject)
                continue
            src = scans / folder
            if not src.is_dir():
                report.missing.append(subject)
                continue
            _place(src, out / folder, copy_mode)
            report.copied.append(folder)
    return report
