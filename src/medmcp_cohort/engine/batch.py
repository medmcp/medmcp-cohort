"""Plan a batch roll-out: resolve every subject('s session)'s inputs up front.

Before a distilled workflow is mapped over a whole cohort, this materializes the
per-item **input -> output mapping** as a reviewable table: for each subject (or
subject-session) it id-resolves the imaging folder and globs every required input
role, flagging the items whose files are missing or ambiguous.

The deterministic roll-out has no LLM in the loop, so it cannot adapt to a
subject whose files are named differently from the prototype. The divergent items
must therefore be surfaced *before* execution and escalated to the user (who
supplies an ``id_pattern``/``session_pattern``, edits the row, or excludes it) —
this module builds that manifest. It mirrors the id-resolution contract of
:mod:`medmcp_cohort.engine.identifiers`: auto-resolve the confident items, flag
the rest rather than guessing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import anndata as ad
import pandas as pd

from medmcp_cohort.engine.derivatives import is_derived
from medmcp_cohort.engine.identifiers import resolve_id_mapping

Status = Literal["ok", "missing", "ambiguous"]


@dataclass
class BatchPlan:
    """A per-item input->output manifest for a batch roll-out.

    Attributes:
        rows: One dict per map unit, with keys ``subject`` (and ``session`` when
            longitudinal), one column per input role (resolved absolute path, or
            ``""`` when unresolved), an optional ``output_dir``, ``status``, and a
            human ``reason`` for any non-``ok`` item.
        roles: The input-role names (columns) resolved per item.
        longitudinal: True when the cohort carries a per-session column.
        subject_strategy: Name of the id-extraction strategy that matched subjects
            to imaging folders.
        session_strategy: Session strategy name, or None when cross-sectional.
        coverage: Fraction of subjects matched to an imaging folder (0.0-1.0).
        n_ok: Items whose every input role resolved to exactly one file.
        n_flagged: Items needing attention (missing or ambiguous).
        needs_confirmation: True if any item is flagged, coverage is incomplete,
            or the subject match was ambiguous — the roll-out must not proceed
            until the user resolves these.
    """

    rows: list[dict[str, object]]
    roles: list[str]
    longitudinal: bool
    subject_strategy: str
    session_strategy: str | None = None
    coverage: float = 0.0
    n_ok: int = 0
    n_flagged: int = 0
    needs_confirmation: bool = False


def _resolve_roles(item_dir: Path, inputs: Mapping[str, str]) -> tuple[dict[str, str], Status, str]:
    """Glob each input role inside one item's folder and classify the outcome.

    Args:
        item_dir: The subject (or subject-session) folder to search.
        inputs: Mapping of role name to a recursive glob (e.g. ``"*FLAIR*.nii.gz"``).

    Returns:
        ``(paths, status, reason)`` where ``paths`` maps each role to the resolved
        absolute path (or ``""``). ``status`` is ``"ambiguous"`` if any role
        matched several files, ``"missing"`` if any role matched none, else
        ``"ok"``; ``reason`` explains a non-ok status.
    """
    paths: dict[str, str] = {}
    missing: list[str] = []
    ambiguous: list[tuple[str, list[str]]] = []
    for role, pattern in inputs.items():
        matches = sorted(item_dir.rglob(pattern))
        if "desc-" not in pattern:
            # A mask or registered image a MedMCP tool wrote beside the scan
            # (FLAIR_label-lesion_desc-lstai_mask.nii.gz next to FLAIR.nii.gz) would
            # make "*FLAIR*" ambiguous; only a glob that names desc- asks for one.
            matches = [m for m in matches if not is_derived(m, below=item_dir)]
        if not matches:
            paths[role] = ""
            missing.append(role)
        elif len(matches) > 1:
            paths[role] = ""
            ambiguous.append((role, sorted({m.parent.name for m in matches})))
        else:
            paths[role] = str(matches[0])
    if ambiguous:
        role, subfolders = ambiguous[0]
        if len(subfolders) > 1:
            # Matches spread across sibling sub-folders almost always means the
            # imaging is longitudinal (one folder per timepoint) but the cohort
            # is being treated cross-sectionally — point the caller at the fix.
            reason = (
                f"role {role!r} matches files in several sub-folders "
                f"({', '.join(subfolders[:5])}); the imaging looks longitudinal — pass "
                f"session=<timepoint> to pin one, or ingest with a session column"
            )
        else:
            reason = f"role {role!r} matches several files in {subfolders[0]!r}; narrow the glob"
        return paths, "ambiguous", reason
    if missing:
        return paths, "missing", f"no file matched role(s): {', '.join(missing)}"
    return paths, "ok", ""


def _units(adata: ad.AnnData) -> tuple[list[tuple[str, str | None]], bool]:
    """Enumerate the map units of a cohort as ``(subject, session_or_None)`` pairs."""
    subject_col = adata.uns.get("subject_col")
    session_col = adata.uns.get("session_col")
    if subject_col and session_col:
        obs = cast("pd.DataFrame", adata.obs)
        subjects = obs[str(subject_col)].astype(str)
        sessions = obs[str(session_col)].astype(str)
        return [(s, t) for s, t in zip(subjects, sessions, strict=True)], True
    return [(str(name), None) for name in adata.obs_names], False


def plan_batch(
    adata: ad.AnnData,
    scans_dir: str | Path,
    inputs: Mapping[str, str],
    *,
    id_pattern: str | None = None,
    session_pattern: str | None = None,
    session: str | None = None,
    output_root: str | Path | None = None,
) -> BatchPlan:
    """Resolve every cohort item's input files into a reviewable batch manifest.

    Id-resolves each subject (and session) to its imaging folder, then globs each
    input role inside that folder. Confident items come back ``ok``; items whose
    files are missing or ambiguously named are flagged for the user rather than
    guessed — so a batch roll-out never silently feeds the wrong file to a tool.

    Args:
        adata: The (already filtered) cohort. Its ``uns`` ``subject_col`` /
            ``session_col`` drive whether units are subjects or subject-sessions.
        scans_dir: Imaging tree of ``<subject>/`` (or ``<subject>/<session>/``)
            folders.
        inputs: Mapping of input-role name to a recursive glob resolved inside each
            item's folder (e.g. ``{"flair": "*FLAIR*.nii.gz", "mask": "*MASK*.nii.gz"}``).
        id_pattern: Optional regex (named ``subject`` group) overriding subject
            id-resolution when the auto-inferred strategy is wrong.
        session_pattern: Optional regex (named ``session`` group) overriding
            session id-resolution for longitudinal cohorts.
        session: Pin a single timepoint for a **cross-sectional** cohort whose
            imaging is organized in per-session sub-folders (e.g. ``session="T1"``
            scopes every subject's search to its ``T1/`` folder). Ignored for
            longitudinal cohorts (their per-row session is used instead).
        output_root: When given, each item gets a planned ``output_dir`` column at
            ``output_root/<subject>[/<session>]`` — the output side of the mapping.

    Returns:
        A :class:`BatchPlan`.
    """
    scans = Path(scans_dir)
    folders = sorted(p.name for p in scans.iterdir() if p.is_dir())
    units, longitudinal = _units(adata)
    roles = list(inputs)

    subjects = [u[0] for u in units]
    subject_match = resolve_id_mapping(sorted(set(subjects)), folders, pattern=id_pattern)
    subject_to_folder = subject_match.mapping

    # Session sub-folders present under any subject (e.g. T1/T2 timepoints).
    session_names = sorted(
        {sub.name for f in folders for sub in (scans / f).iterdir() if sub.is_dir()}
    )
    session_to_folder: dict[str, str] = {}
    session_strategy: str | None = None
    pinned_folder: str | None = None
    if longitudinal:
        sessions = sorted({u[1] for u in units if u[1] is not None})
        session_match = resolve_id_mapping(sessions, session_names, pattern=session_pattern)
        session_to_folder = session_match.mapping
        session_strategy = session_match.strategy
    elif session is not None and session_names:
        # Cross-sectional cohort pinned to one timepoint: resolve it once and scope
        # every subject's search to that sub-folder (so longitudinal trees don't
        # collide across timepoints).
        pin_match = resolve_id_mapping([session], session_names, pattern=session_pattern)
        pinned_folder = pin_match.mapping.get(session)
        session_strategy = pin_match.strategy

    out_root = Path(output_root) if output_root is not None else None
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str | None]] = set()
    for subject, unit_session in units:
        if (subject, unit_session) in seen:
            continue
        seen.add((subject, unit_session))
        row: dict[str, object] = {"subject": subject}
        if longitudinal:
            row["session"] = unit_session

        folder = subject_to_folder.get(subject)
        if unit_session is not None:
            sub_folder = session_to_folder.get(unit_session)
        else:
            sub_folder = pinned_folder
        item_dir: Path | None = None
        if folder is None:
            status: Status = "missing"
            reason = "no imaging folder resolved for subject"
            for role in roles:
                row[role] = ""
        elif longitudinal and sub_folder is None:
            status, reason = "missing", "no imaging folder resolved for session"
            for role in roles:
                row[role] = ""
        elif session is not None and not longitudinal and sub_folder is None:
            status, reason = "missing", f"no {session!r} timepoint folder under this subject"
            for role in roles:
                row[role] = ""
        else:
            item_dir = scans / folder / sub_folder if sub_folder else scans / folder
            if not item_dir.is_dir():
                status, reason = "missing", f"folder does not exist: {item_dir}"
                for role in roles:
                    row[role] = ""
            else:
                paths, status, reason = _resolve_roles(item_dir, inputs)
                row.update(paths)

        if out_root is not None:
            dest = out_root / subject / unit_session if unit_session else out_root / subject
            row["output_dir"] = str(dest)
        row["status"] = status
        row["reason"] = reason
        rows.append(row)

    n_ok = sum(1 for r in rows if r["status"] == "ok")
    n_flagged = len(rows) - n_ok
    needs_confirmation = n_flagged > 0 or subject_match.coverage < 1.0 or subject_match.ambiguous
    return BatchPlan(
        rows=rows,
        roles=roles,
        longitudinal=longitudinal,
        subject_strategy=subject_match.strategy,
        session_strategy=session_strategy,
        coverage=subject_match.coverage,
        n_ok=n_ok,
        n_flagged=n_flagged,
        needs_confirmation=needs_confirmation,
    )


def plan_to_frame(plan: BatchPlan) -> pd.DataFrame:
    """Render a :class:`BatchPlan` as a column-ordered DataFrame for CSV output."""
    lead = ["subject"] + (["session"] if plan.longitudinal else [])
    tail = (["output_dir"] if any("output_dir" in r for r in plan.rows) else []) + [
        "status",
        "reason",
    ]
    columns = lead + plan.roles + tail
    return pd.DataFrame(plan.rows, columns=pd.Index(columns))
