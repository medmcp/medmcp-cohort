"""Merge imaging-derived biomarkers onto the clinical cohort.

Convention-bridging (clinical ``1`` vs imaging ``Patient-1``) is delegated to
:func:`resolve_id_mapping`; the actual column join is plain pandas. For
longitudinal cohorts the subject and session conventions are reconciled
independently and the join is on the (subject, session) pair. Unmatched rows are
reported, never silently dropped, so the agent can stop at the approval gate when
coverage is incomplete.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import anndata as ad
import pandas as pd

from medmcp_cohort.engine.identifiers import IdMatch, resolve_id_mapping


@dataclass(frozen=True)
class MergeReport:
    """Diagnostics for a biomarker merge.

    Attributes:
        added_columns: Biomarker columns written onto the cohort ``.obs``.
        match: The id-resolution result (strategy, coverage, unmatched ids).
    """

    added_columns: list[str]
    match: IdMatch


def _row_to_obs_cross_sectional(
    adata: ad.AnnData, biomarkers: pd.DataFrame, id_column: str, id_pattern: str | None
) -> tuple[dict[Hashable, str], IdMatch]:
    """Map each biomarker row to a cohort observation by single-id resolution."""
    match = resolve_id_mapping(
        list(adata.obs_names), biomarkers[id_column].astype(str).tolist(), pattern=id_pattern
    )
    bio_to_cohort = {bio: cohort for cohort, bio in match.mapping.items()}
    row_to_obs: dict[Hashable, str] = {}
    used: set[str] = set()
    for row_id, key in biomarkers[id_column].astype(str).items():
        cohort = bio_to_cohort.get(str(key))
        if cohort is not None and cohort not in used:
            row_to_obs[row_id] = cohort
            used.add(cohort)
    return row_to_obs, match


def _row_to_obs_longitudinal(
    adata: ad.AnnData,
    biomarkers: pd.DataFrame,
    id_column: str,
    session_column: str,
    id_pattern: str | None,
) -> tuple[dict[Hashable, str], IdMatch]:
    """Map each biomarker row to a cohort observation by (subject, session)."""
    subject_col = adata.uns.get("subject_col")
    session_meta = adata.uns.get("session_col")
    if not subject_col or not session_meta:
        raise ValueError(
            "cohort has no session info; re-ingest the clinical table with session_col "
            "to merge longitudinal biomarkers"
        )
    cohort_subject = adata.obs[subject_col].astype(str)
    cohort_session = adata.obs[session_meta].astype(str)
    bio_subject = biomarkers[id_column].astype(str)
    bio_session = biomarkers[session_column].astype(str)

    # Reconcile subject and session conventions independently.
    subject_match = resolve_id_mapping(
        cohort_subject.unique().tolist(), bio_subject.unique().tolist(), pattern=id_pattern
    )
    session_match = resolve_id_mapping(
        cohort_session.unique().tolist(), bio_session.unique().tolist()
    )
    bio_subject_to_cohort = {b: c for c, b in subject_match.mapping.items()}
    bio_session_to_cohort = {b: c for c, b in session_match.mapping.items()}
    cohort_key_to_obs = {
        (s, t): name
        for s, t, name in zip(cohort_subject, cohort_session, adata.obs_names, strict=True)
    }

    row_to_obs: dict[Hashable, str] = {}
    matched_bio: dict[str, str] = {}
    for row_id in biomarkers.index:
        subject = bio_subject_to_cohort.get(bio_subject.loc[row_id])
        session = bio_session_to_cohort.get(bio_session.loc[row_id])
        if subject is None or session is None:
            continue
        obs_name = cohort_key_to_obs.get((subject, session))
        if obs_name is not None:
            row_to_obs[row_id] = obs_name
            matched_bio[obs_name] = f"{bio_subject.loc[row_id]}|{bio_session.loc[row_id]}"

    matched = set(row_to_obs.values())
    unmatched_right = [
        f"{bio_subject.loc[i]}|{bio_session.loc[i]}"
        for i in biomarkers.index
        if i not in row_to_obs
    ]
    match = IdMatch(
        strategy=f"subject:{subject_match.strategy}+session:{session_match.strategy}",
        mapping=matched_bio,
        unmatched_left=[n for n in adata.obs_names if n not in matched],
        unmatched_right=unmatched_right,
        ambiguous=subject_match.ambiguous or session_match.ambiguous,
        coverage=len(matched) / adata.n_obs if adata.n_obs else 0.0,
    )
    return row_to_obs, match


def merge_biomarker_table(
    adata: ad.AnnData,
    biomarkers: pd.DataFrame,
    *,
    id_column: str,
    value_columns: list[str] | None = None,
    id_pattern: str | None = None,
    session_column: str | None = None,
) -> tuple[ad.AnnData, MergeReport]:
    """Join biomarker columns onto a cohort's observations by resolved id.

    Args:
        adata: The clinical cohort (observations indexed by subject, or by
            subject-session for a longitudinal cohort).
        biomarkers: A table of imaging-derived biomarkers (one row per subject, or
            per subject-session when ``session_column`` is given).
        id_column: The column in ``biomarkers`` holding the subject identifier.
        value_columns: Biomarker columns to merge. Defaults to every column other
            than ``id_column`` (and ``session_column``).
        id_pattern: Optional regex override for subject-id extraction.
        session_column: Optional session column in ``biomarkers`` for longitudinal
            merges; requires the cohort to have been ingested with a session.

    Returns:
        A new AnnData with the biomarker columns added to ``.obs`` (NaN where a
        row had no match), and a :class:`MergeReport`.

    Raises:
        KeyError: If a referenced column is absent.
        ValueError: If ``session_column`` is given but the cohort lacks sessions.
    """
    reserved = {id_column} | ({session_column} if session_column else set())
    for col in reserved:
        if col not in biomarkers.columns:
            raise KeyError(f"column {col!r} not in biomarker columns: {list(biomarkers.columns)}")
    columns = value_columns or [c for c in biomarkers.columns if c not in reserved]
    missing = [c for c in columns if c not in biomarkers.columns]
    if missing:
        raise KeyError(f"value columns not in biomarker table: {missing}")

    if session_column is None:
        row_to_obs, match = _row_to_obs_cross_sectional(adata, biomarkers, id_column, id_pattern)
    else:
        row_to_obs, match = _row_to_obs_longitudinal(
            adata, biomarkers, id_column, session_column, id_pattern
        )

    merged = adata.copy()
    for column in columns:
        values = {obs: biomarkers.at[row_id, column] for row_id, obs in row_to_obs.items()}
        series = pd.Series(values, dtype=object).reindex(merged.obs_names)
        if pd.api.types.is_numeric_dtype(biomarkers[column]):
            # Keep numbers numeric even when few or no rows matched (an all-missing
            # object column cannot be written to .h5ad).
            series = pd.to_numeric(series, errors="coerce")
        elif series.isna().all():
            series = pd.Series(pd.Categorical(series), index=merged.obs_names)
        merged.obs[column] = series
    return merged, MergeReport(added_columns=list(columns), match=match)
