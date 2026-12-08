"""Tool: plan a batch roll-out as a reviewable input->output manifest CSV."""

from __future__ import annotations

from pathlib import Path

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning

_MAX_FLAGGED = 20


class PlanResult(NoticeField):
    """Result of planning a batch roll-out over a cohort.

    Attributes:
        plan_path: Absolute path to the written ``<cohort name>_batch_plan.csv``
            manifest.
        sidecar_path: Its ``.json`` sidecar (sources, tool, input globs).
        n_units: Map units planned (subjects, or subject-sessions when longitudinal).
        n_ok: Units whose every input role resolved to exactly one file.
        n_flagged: Units needing attention before roll-out (missing/ambiguous).
        longitudinal: True when the plan is per subject-session.
        roles: The input-role names resolved per item.
        id_strategy: The strategy that matched subjects to imaging folders.
        session_strategy: The session strategy, or None when cross-sectional.
        coverage: Fraction of subjects matched to an imaging folder.
        flagged: The flagged units (subject[/session], status, reason), truncated.
        needs_confirmation: True while any unit is unresolved — do not roll out yet.
        _render: Mandatory display instructions for this result.
    """

    plan_path: str
    sidecar_path: str | None
    n_units: int
    n_ok: int
    n_flagged: int
    longitudinal: bool
    roles: list[str]
    id_strategy: str
    session_strategy: str | None
    coverage: float
    flagged: list[dict[str, str]]
    needs_confirmation: bool
    _render: str


def plan_batch(
    cohort_path: Path,
    scans_dir: Path,
    inputs: dict[str, str],
    output_dir: Path | None = None,
    id_pattern: str | None = None,
    session_pattern: str | None = None,
    session: str | None = None,
    output_root: Path | None = None,
) -> PlanResult:
    r"""Build a reviewable input->output manifest before rolling a workflow over a cohort.

    For every subject (or subject-session) this id-resolves the imaging folder and
    globs each required input role, writing a ``<cohort name>_batch_plan.csv``
    (in ``results/medmcp/cohort/``) the user reviews
    and edits. Confident items are ``ok``; items whose files are missing or
    ambiguously named are **flagged** rather than guessed — so the deterministic
    roll-out (which has no LLM to adapt per subject) never feeds a tool the wrong
    file. When ``needs_confirmation`` is true, stop and escalate the flagged rows.

    Args:
        cohort_path: Absolute path to the (filtered) cohort ``.h5ad``.
        scans_dir: Imaging tree of ``<subject>/`` (or ``<subject>/<session>/``)
            folders.
        inputs: Mapping of input-role name to a recursive glob resolved inside each
            item's folder, e.g. ``{"flair": "*FLAIR*.nii.gz", "mask": "*MASK*.nii.gz"}``.
            Files MedMCP tools wrote beside the scans (``*_desc-<method>*`` masks,
            registered images, their sidecars) are not matched unless the glob
            asks for them with ``desc-`` (e.g. ``"*_label-lesion_desc-lstai_mask.nii.gz"``).
        output_dir: Optional; leave it out. Folder for the manifest CSV, by
            default ``results/medmcp/cohort/`` in the workspace. A folder given is
            used as it is.
        id_pattern: Optional regex (named ``subject`` group) overriding subject
            id-resolution, supplied after the user confirms the convention.
        session_pattern: Optional regex (named ``session`` group) overriding
            session id-resolution for longitudinal cohorts.
        session: Pin one timepoint for a cross-sectional cohort whose scans are in
            per-session sub-folders (e.g. ``session="T1"`` searches each subject's
            ``T1/`` folder only). Use this when items flag ambiguous because the
            glob matches the same modality across several timepoint folders.
        output_root: Optional root for the planned per-item ``output_dir`` column
            (the output side of the mapping). Leave it out to let each tool write
            where MedMCP's convention puts its outputs (masks beside the scans).

    Returns:
        A :class:`PlanResult` describing the manifest and any flagged items.
    """
    check_output_inside(output_dir, "output_dir")
    check_output_inside(output_root, "output_root")
    from medmcp_cohort.engine.drafts import refuse_draft

    # A DRAFT review is not a selection or a data table: refuse it with the
    # confirm_selection call instead of reading it.
    refuse_draft([cohort_path, scans_dir], what="plan_batch")
    from medmcp_cohort.engine.index_upkeep import check_manifest_index

    unchecked = check_manifest_index([cohort_path, scans_dir], what="plan_batch")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import load_anndata, save_table
    from medmcp_cohort.engine.batch import plan_batch as _plan_batch
    from medmcp_cohort.engine.batch import plan_to_frame

    adata = load_anndata(cohort_path)
    plan = _plan_batch(
        adata,
        scans_dir,
        inputs,
        id_pattern=id_pattern,
        session_pattern=session_pattern,
        session=session,
        output_root=output_root,
    )
    frame = plan_to_frame(plan)
    dest = save_table(
        frame,
        _files.output_path(f"{_files.stem(cohort_path)}_batch_plan", ".csv", output_dir=output_dir),
    )
    sidecar = _files.sidecar(
        dest,
        tool="plan_batch",
        sources=[cohort_path, scans_dir],
        parameters={
            "inputs": dict(inputs),
            "id_pattern": id_pattern,
            "session_pattern": session_pattern,
            "session": session,
            "output_root": output_root,
        },
    )

    flagged: list[dict[str, str]] = []
    for row in plan.rows:
        if row["status"] == "ok":
            continue
        entry = {
            "subject": str(row["subject"]),
            "status": str(row["status"]),
            "reason": str(row["reason"]),
        }
        if plan.longitudinal:
            entry["session"] = str(row.get("session"))
        flagged.append(entry)

    reply = PlanResult(
        plan_path=str(dest),
        sidecar_path=sidecar,
        n_units=len(plan.rows),
        n_ok=plan.n_ok,
        n_flagged=plan.n_flagged,
        longitudinal=plan.longitudinal,
        roles=plan.roles,
        id_strategy=plan.subject_strategy,
        session_strategy=plan.session_strategy,
        coverage=round(plan.coverage, 3),
        flagged=flagged[:_MAX_FLAGGED],
        needs_confirmation=plan.needs_confirmation,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report n_ok of n_units resolved, the plan_path, and the id_strategy "
            "(and session_strategy) used to match subjects to imaging folders.\n"
            "If needs_confirmation is true, STOP and escalate: list the flagged "
            "subjects (study ids, not PHI) with their reason, and ask the user to "
            "either supply an id_pattern/session_pattern, edit the plan CSV, or "
            "exclude those rows — do NOT roll out over a cohort with unresolved items.\n"
            "If reasons mention matches across several sub-folders (longitudinal "
            "imaging), do NOT keep guessing globs with bash — re-run plan_batch with "
            "session=<timepoint> (e.g. session='T1') to scope each subject to one "
            "timepoint folder.\n"
            "NEXT ACTION: once every unit is 'ok' (or the user approves the plan), "
            "roll out the distilled workflow over the manifest's rows — one "
            "deterministic run per row, no per-subject bash."
        ),
    )
    warning = data_folder_warning(output_dir, [cohort_path, scans_dir])
    announce(reply, " ".join(part for part in (unchecked, warning) if part))
    return reply
