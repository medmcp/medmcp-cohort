"""Publication-style cohort summary (Table 1) via tableone."""

from __future__ import annotations

from typing import cast

import anndata as ad
import pandas as pd
from tableone import TableOne

_MAX_CATEGORICAL_LEVELS = 20


def cohort_table_one(
    adata: ad.AnnData,
    *,
    columns: list[str] | None = None,
    groupby: str | None = None,
    categorical: list[str] | None = None,
) -> TableOne:
    """Build a Table 1 summary of the cohort.

    Args:
        adata: The cohort (summarised from ``.obs``).
        columns: Variables to summarise. Defaults to the numeric features plus
            low-cardinality categoricals (high-cardinality id-like columns are
            excluded so the table stays readable).
        groupby: Optional variable to stratify the table by (adds per-group
            columns and a p-value).
        categorical: Variables to treat as categorical. Defaults to the
            non-numeric columns among ``columns``.

    Returns:
        A :class:`tableone.TableOne` (``.tableone`` is the rendered DataFrame).
    """
    frame = cast("pd.DataFrame", adata.obs).copy().reset_index(drop=True)
    frame.columns = frame.columns.astype(str)
    # The .h5ad roundtrip stores string columns as pandas categoricals, which
    # tableone + pandas 2 mishandle during the grouped pivot; de-categorize.
    for column in frame.columns:
        if isinstance(frame[column].dtype, pd.CategoricalDtype):
            frame[column] = frame[column].astype("object")
    numeric_features = {str(name) for name in adata.var_names}

    if columns is None:
        chosen: list[str] = []
        for column in map(str, frame.columns):
            if column == groupby:
                continue
            if (
                column in numeric_features
                or frame[column].nunique(dropna=True) <= _MAX_CATEGORICAL_LEVELS
            ):
                chosen.append(column)
        columns = chosen

    if categorical is None:
        categorical = [c for c in columns if c not in numeric_features]

    return TableOne(
        frame,
        columns=columns,
        categorical=categorical,
        groupby=groupby,
        pval=groupby is not None,
    )
