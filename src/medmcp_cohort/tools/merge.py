"""Tool: merge imaging-derived biomarkers onto a clinical cohort."""

from __future__ import annotations

from pathlib import Path

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning

_MAX_REPORTED_IDS = 20


class MergeResult(NoticeField):
    """Result of merging a biomarker table onto a cohort.

    Attributes:
        anndata_path: Absolute path to the written merged ``.h5ad``.
        sidecar_path: Its ``.json`` sidecar (the cohort and the biomarker table,
            id settings).
        added_columns: Biomarker columns added to the cohort.
        id_strategy: The id-resolution strategy chosen automatically, or
            ``explicit (...)`` for an ``id_pattern``, with how ids were compared.
        coverage: Fraction of cohort subjects that received biomarker values.
        n_matched: Number of subjects matched.
        unmatched_subjects: Cohort ids with no biomarker match (truncated).
        unmatched_biomarkers: Biomarker ids with no cohort match (truncated).
        ambiguous: True if some ids were left unmatched to avoid guessing.
        _render: Mandatory display instructions for this result.
    """

    anndata_path: str
    sidecar_path: str | None
    added_columns: list[str]
    id_strategy: str
    coverage: float
    n_matched: int
    sample_mapping: dict[str, str]
    needs_confirmation: bool
    unmatched_subjects: list[str]
    unmatched_biomarkers: list[str]
    ambiguous: bool
    _render: str


def merge_biomarkers(
    cohort_path: Path,
    biomarker_table: Path,
    id_column: str,
    output_dir: Path | None = None,
    value_columns: list[str] | None = None,
    header_row: int = 0,
    id_pattern: str | None = None,
    session_column: str | None = None,
    sheet: str | None = None,
) -> MergeResult:
    r"""Merge an imaging-derived biomarker table onto a clinical cohort by subject id.

    Subject-id conventions are reconciled automatically (e.g. clinical ``1`` to
    imaging ``Patient-1``); the chosen strategy, a sample mapping, and coverage are
    reported so the agent can confirm with the user before analysing. Unmatched
    subjects receive missing values rather than being dropped. If auto-resolution
    is wrong, ask the user for the convention and pass it back as ``id_pattern``.

    Args:
        cohort_path: Absolute path to the cohort ``.h5ad`` (from ``ingest_table``).
        biomarker_table: Absolute path to a ``.csv``/``.tsv``/``.xlsx``/``.xls`` of
            biomarkers, one row per subject.
        id_column: Column in the biomarker table holding the subject identifier.
        output_dir: Optional; leave it out. Folder for
            ``<cohort name>_merged.h5ad``, by default ``results/medmcp/cohort/`` in
            the workspace. A folder given is used as it is.
        value_columns: Biomarker columns to merge (default: all but ``id_column``).
        header_row: Zero-based header row for the biomarker table (default 0).
        id_pattern: Optional regex override for id extraction, supplied after the
            user disambiguates a convention (e.g. ``r"sub-(?P<subject>\\d+)"``).
            Applied to both tables; a table where it matches no id keeps its ids
            as written. All-digit ids on both sides compare as integers
            (``patient(\\d+)`` on ``patient01`` matches cohort id ``1``).
        session_column: Optional session column in the biomarker table for a
            longitudinal merge; the cohort must have been ingested with a session.
        sheet: Excel sheet name of the biomarker table (default: the first sheet).

    Returns:
        A :class:`MergeResult` including a sample mapping and match coverage.
    """
    check_output_inside(output_dir, "output_dir")
    from medmcp_cohort.engine.drafts import refuse_draft

    # A DRAFT review is not a selection or a data table: refuse it with the
    # confirm_selection call instead of reading it.
    refuse_draft([cohort_path, biomarker_table], what="merge_biomarkers")
    from medmcp_cohort.engine.index_upkeep import check_manifest_index

    unchecked = check_manifest_index([cohort_path, biomarker_table], what="merge_biomarkers")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import (
        load_anndata,
        merge_biomarker_table,
        read_table,
        save_anndata,
    )

    adata = load_anndata(cohort_path)
    biomarkers = read_table(biomarker_table, header_row=header_row, sheet=sheet)
    merged, report = merge_biomarker_table(
        adata,
        biomarkers,
        id_column=id_column,
        value_columns=value_columns,
        id_pattern=id_pattern,
        session_column=session_column,
    )
    dest = save_anndata(
        merged,
        _files.output_path(f"{_files.stem(cohort_path)}_merged", ".h5ad", output_dir=output_dir),
    )
    sidecar = _files.sidecar(
        dest,
        tool="merge_biomarkers",
        sources=[cohort_path, biomarker_table],
        parameters={
            "id_column": id_column,
            "value_columns": value_columns,
            "header_row": header_row,
            "id_pattern": id_pattern,
            "session_column": session_column,
            "sheet": sheet,
        },
    )

    match = report.match
    needs_confirmation = match.coverage < 1.0 or match.ambiguous
    sample_mapping = dict(list(match.mapping.items())[:_MAX_REPORTED_IDS])
    reply = MergeResult(
        anndata_path=str(dest),
        sidecar_path=sidecar,
        added_columns=report.added_columns,
        id_strategy=match.strategy,
        coverage=round(match.coverage, 4),
        n_matched=len(match.mapping),
        sample_mapping=sample_mapping,
        needs_confirmation=needs_confirmation,
        unmatched_subjects=match.unmatched_left[:_MAX_REPORTED_IDS],
        unmatched_biomarkers=match.unmatched_right[:_MAX_REPORTED_IDS],
        ambiguous=match.ambiguous,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Show id_strategy, coverage, n_matched, and the sample_mapping so the user "
            "can see how ids were matched (e.g. '1 -> Patient-1').\n"
            "If needs_confirmation is true (coverage < 1.0 or ambiguous), STOP: present "
            "the unmatched ids and ask the user how to proceed. If they give a rule, "
            "re-run with id_pattern set to their convention — do not guess or silently "
            "analyse a partial merge.\n"
            "Even when coverage is 1.0, briefly confirm the sample_mapping looks right "
            "before analysing.\n"
            "Do not display row-level subject values.\n"
            "NEXT ACTION: once the merge is confirmed, export_cohort (no scans_dir) and "
            "relate a biomarker to a clinical score with medmcp-stats on its "
            "clinical_path (correlate, Spearman for ordinal scores like EDSS; regress to "
            "adjust for confounders)."
        ),
    )
    warning = data_folder_warning(output_dir, [cohort_path, biomarker_table])
    announce(reply, " ".join(part for part in (unchecked, warning) if part))
    return reply
