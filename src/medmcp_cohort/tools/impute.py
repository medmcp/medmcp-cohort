"""Tool: impute missing numeric values in a cohort."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict


class ImputeResult(TypedDict):
    """Result of imputing a cohort.

    Attributes:
        anndata_path: Absolute path to the imputed cohort ``.h5ad``.
        method: The imputation method used.
        filled: Variable -> number of values imputed (only where > 0).
        total_filled: Total values imputed.
        _render: Mandatory display instructions for this result.
    """

    anndata_path: str
    method: str
    filled: dict[str, int]
    total_filled: int
    _render: str


def impute(
    anndata_path: Path,
    output_dir: Path,
    method: Literal["mean", "median", "most_frequent", "knn"] = "median",
    variables: list[str] | None = None,
    n_neighbors: int = 5,
) -> ImputeResult:
    """Impute missing numeric values in the cohort (scikit-learn).

    Imputation changes the data — propose it explicitly and report what was filled.
    For skewed clinical variables, ``median`` is usually safer than ``mean``;
    ``knn`` borrows from similar subjects.

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        output_dir: Workspace directory for the imputed ``.h5ad``. Writing outside
            it is not permitted.
        method: ``"mean"``, ``"median"``, ``"most_frequent"``, or ``"knn"``.
        variables: Numeric features to impute (default: all numeric features).
        n_neighbors: Neighbours for ``"knn"``.

    Returns:
        An :class:`ImputeResult` describing what was filled.
    """
    # Imported here, not at module scope: this pulls in ehrapy/anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import impute_cohort, load_anndata, save_anndata

    adata = load_anndata(anndata_path)
    imputed, filled = impute_cohort(
        adata, method=method, variables=variables, n_neighbors=n_neighbors
    )
    dest = save_anndata(imputed, Path(output_dir) / f"{Path(anndata_path).stem}_imputed.h5ad")
    nonzero = {variable: count for variable, count in filled.items() if count > 0}
    return ImputeResult(
        anndata_path=str(dest),
        method=method,
        filled=nonzero,
        total_filled=sum(filled.values()),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report the method, total_filled, and the per-variable filled counts. Make "
            "clear that values were imputed (not measured), and that downstream results "
            "depend on this choice.\n"
            "Report only aggregate counts, never row-level subject values.\n"
            "NEXT ACTION: continue the analysis on the imputed cohort, or try a different "
            "method and compare."
        ),
    )
