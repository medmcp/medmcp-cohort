"""Statistical plots (seaborn) rendered to PNG for the workspace viewer.

A composable visualisation primitive: plot any variable(s) from a cohort. Uses a
headless Agg backend so it runs in containers without a display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from anndata import AnnData
from scipy import stats

PlotKind = Literal["scatter", "box", "violin", "hist"]


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return a cohort column coerced to numeric (non-numeric become NaN)."""
    if column not in frame.columns:
        raise KeyError(f"variable {column!r} not in cohort columns: {list(frame.columns)}")
    return cast("pd.Series", pd.to_numeric(frame[column], errors="coerce"))


def render_cohort_plot(
    adata: AnnData,
    *,
    kind: PlotKind,
    x: str,
    output_path: str | Path,
    y: str | None = None,
    groupby: str | None = None,
    log_x: bool = False,
) -> int:
    """Render a cohort plot to ``output_path`` and return the number of points drawn.

    Args:
        adata: The cohort (variables read from ``.obs``).
        kind: ``"scatter"`` (+regression), ``"box"``, ``"violin"``, or ``"hist"``.
        x: The x variable (the numeric variable for ``"hist"``; the group for
            ``"box"``/``"violin"`` if ``groupby`` is not given).
        output_path: Destination ``.png``.
        y: The y variable (required for scatter/box/violin).
        groupby: Optional grouping variable (hue for scatter; the category axis
            for box/violin).
        log_x: Log-scale the x axis (useful for skewed volumes).

    Returns:
        The number of complete observations drawn.

    Raises:
        KeyError: If a named variable is absent.
        ValueError: If a required variable for the chosen kind is missing.
    """
    frame = cast("pd.DataFrame", adata.obs).copy()
    frame.columns = frame.columns.astype(str)
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(7, 5.5))

    if kind == "hist":
        series = _numeric(frame, x).dropna()
        sns.histplot(x=series, kde=True, ax=ax, color="#4C72B0")
        ax.set_xlabel(x)
        n = int(series.shape[0])
    elif kind == "scatter":
        if y is None:
            raise ValueError("scatter requires both x and y")
        data = pd.DataFrame({x: _numeric(frame, x), y: _numeric(frame, y)})
        if groupby is not None:
            data[groupby] = frame[groupby].to_numpy()
        data = data.dropna(subset=[x, y])
        sns.regplot(data=data, x=x, y=y, ax=ax, scatter=False, color="#55A868")
        sns.scatterplot(data=data, x=x, y=y, hue=groupby, ax=ax, s=60, alpha=0.8)
        rho, pval = cast("tuple[float, float]", stats.spearmanr(data[x], data[y]))
        ax.set_title(f"Spearman r = {rho:.2f}, p = {pval:.3g} (n = {len(data)})")
        n = int(data.shape[0])
    else:  # box / violin
        if y is None:
            raise ValueError(f"{kind} requires y (and a group via x or groupby)")
        group = groupby or x
        data = pd.DataFrame({group: frame[group].astype(str), y: _numeric(frame, y)}).dropna()
        draw = sns.violinplot if kind == "violin" else sns.boxplot
        draw(data=data, x=group, y=y, ax=ax, hue=group, legend=False, palette="muted")
        n = int(data.shape[0])

    if log_x:
        ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(Path(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return n


def render_cohort_flow(steps: list[tuple[str, int]], output_path: str | Path) -> None:
    """Render an inclusion/exclusion flow (CONSORT-style) to a PNG.

    Args:
        steps: Ordered ``(description, n_remaining)`` pairs (first = initial cohort).
        output_path: Destination ``.png``.
    """
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(6.5, 1.5 * len(steps) + 0.5))
    ax.axis("off")
    ax.set_xlim(0, 1.4)
    ax.set_ylim(0, len(steps))
    box = {"boxstyle": "round,pad=0.5", "facecolor": "#DCE6F1", "edgecolor": "#4C72B0"}
    for index, (description, remaining) in enumerate(steps):
        y = len(steps) - index - 0.5
        ax.text(0.5, y, f"{description}\nn = {remaining}", ha="center", va="center", bbox=box)
        if index > 0:
            excluded = steps[index - 1][1] - remaining
            ax.annotate(
                "",
                xy=(0.5, y + 0.28),
                xytext=(0.5, y + 0.72),
                arrowprops={"arrowstyle": "->", "color": "#4C72B0"},
            )
            ax.text(
                0.95,
                y + 0.5,
                f"excluded: {excluded}",
                ha="left",
                va="center",
                fontsize=9,
                color="#888888",
            )
    fig.savefig(Path(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
