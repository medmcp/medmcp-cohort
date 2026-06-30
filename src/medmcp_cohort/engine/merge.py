"""Merge imaging-derived biomarkers onto the clinical cohort.

The convention-bridging (clinical ``1`` vs imaging ``Patient-1``) is delegated to
:func:`resolve_id_mapping`; the actual column join is plain pandas. Unmatched rows
are reported, never silently dropped, so the agent can stop at the approval gate
when coverage is incomplete.
"""

from __future__ import annotations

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


def merge_biomarker_table(
    adata: ad.AnnData,
    biomarkers: pd.DataFrame,
    *,
    id_column: str,
    value_columns: list[str] | None = None,
    id_pattern: str | None = None,
) -> tuple[ad.AnnData, MergeReport]:
    """Join biomarker columns onto a cohort's observations by resolved subject id.

    Args:
        adata: The clinical cohort (observations indexed by subject id).
        biomarkers: A table of imaging-derived biomarkers, one row per subject.
        id_column: The column in ``biomarkers`` holding the subject identifier.
        value_columns: Biomarker columns to merge. Defaults to every column other
            than ``id_column``.
        id_pattern: Optional regex override for id extraction, supplied when the
            user has been asked to disambiguate (otherwise auto-resolved).

    Returns:
        A new AnnData with the biomarker columns added to ``.obs`` (NaN where a
        subject had no match), and a :class:`MergeReport`.

    Raises:
        KeyError: If ``id_column`` or a requested value column is absent.
    """
    if id_column not in biomarkers.columns:
        raise KeyError(
            f"id_column {id_column!r} not in biomarker columns: {list(biomarkers.columns)}"
        )
    columns = value_columns or [c for c in biomarkers.columns if c != id_column]
    missing = [c for c in columns if c not in biomarkers.columns]
    if missing:
        raise KeyError(f"value columns not in biomarker table: {missing}")

    match = resolve_id_mapping(
        list(adata.obs_names), biomarkers[id_column].tolist(), pattern=id_pattern
    )

    indexed = biomarkers.copy()
    indexed["__rawid__"] = indexed[id_column].astype(str)
    indexed = indexed.drop_duplicates("__rawid__").set_index("__rawid__")
    biomarker_id_to_cohort = {bio: cohort for cohort, bio in match.mapping.items()}
    matched = indexed.loc[indexed.index.intersection(biomarker_id_to_cohort), columns]
    matched.index = pd.Index([biomarker_id_to_cohort[i] for i in matched.index])

    merged = adata.copy()
    for column in columns:
        merged.obs[column] = matched[column].reindex(merged.obs_names)
    return merged, MergeReport(added_columns=list(columns), match=match)
