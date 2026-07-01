"""Impute missing values in a cohort's numeric features (scikit-learn).

Imputation changes the data, so it is an explicit, user-approved step that reports
how many values it filled per variable. Operates on the numeric features (the
columns analysis tools read); categorical gaps are out of scope.
"""

from __future__ import annotations

from typing import Literal, cast

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer

ImputeMethod = Literal["mean", "median", "most_frequent", "knn"]


def impute_cohort(
    adata: ad.AnnData,
    *,
    method: ImputeMethod = "median",
    variables: list[str] | None = None,
    n_neighbors: int = 5,
) -> tuple[ad.AnnData, dict[str, int]]:
    """Impute missing numeric values and report how many were filled.

    Args:
        adata: The cohort.
        method: ``"mean"``, ``"median"``, ``"most_frequent"``, or ``"knn"``.
        variables: Numeric features to impute (default: all numeric features).
        n_neighbors: Neighbours for ``"knn"``.

    Returns:
        ``(imputed_cohort, filled)`` where ``filled`` maps each variable to the
        number of values imputed.

    Raises:
        KeyError: If a named variable is absent.
        ValueError: If no numeric features are targeted.
    """
    obs = cast("pd.DataFrame", adata.obs)
    numeric_features = {str(name) for name in adata.var_names}
    targets = list(variables) if variables is not None else sorted(numeric_features)
    for variable in targets:
        if variable not in obs.columns:
            raise KeyError(f"variable {variable!r} not in cohort columns: {list(obs.columns)}")
    targets = [v for v in targets if v in numeric_features]
    if not targets:
        raise ValueError("no numeric features to impute")

    numeric = pd.DataFrame(
        {v: cast("pd.Series", pd.to_numeric(obs[v], errors="coerce")) for v in targets}
    )
    before = {v: int(cast("pd.Series", numeric[v]).isna().sum()) for v in targets}

    imputer = (
        KNNImputer(n_neighbors=n_neighbors) if method == "knn" else SimpleImputer(strategy=method)
    )
    filled_array = imputer.fit_transform(numeric)

    imputed = adata.copy()
    for index, variable in enumerate(targets):
        imputed.obs[variable] = filled_array[:, index]
    # Keep X in sync with the imputed obs numeric features.
    feature_order = [str(name) for name in imputed.var_names]
    rebuilt = pd.DataFrame(
        {
            feature: cast("pd.Series", pd.to_numeric(imputed.obs[feature], errors="coerce"))
            for feature in feature_order
        }
    )
    imputed.X = rebuilt.to_numpy(dtype=float)

    after = {v: int(np.isnan(filled_array[:, i]).sum()) for i, v in enumerate(targets)}
    filled = {v: before[v] - after[v] for v in targets}
    return imputed, filled
