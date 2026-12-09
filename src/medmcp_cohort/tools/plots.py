"""Tool: render a statistical plot of a cohort to the workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from medmcp_cohort.tools import _files
from medmcp_cohort.tools.notice import NoticeField, announce
from medmcp_cohort.tools.workspace import check_output_inside, data_folder_warning


class PlotResult(NoticeField):
    """Result of rendering a cohort plot.

    Attributes:
        figure_path: Absolute path to the written ``.png``.
        sidecar_path: Its ``.json`` sidecar (the cohort, the settings).
        kind: The plot kind drawn.
        n: Number of complete observations plotted.
        _render: Mandatory display instructions for this result.
    """

    figure_path: str
    sidecar_path: str | None
    kind: str
    n: int
    _render: str


def plot(
    anndata_path: Path,
    kind: Literal["scatter", "box", "violin", "hist"],
    x: str,
    y: str | None = None,
    groupby: str | None = None,
    log_x: bool = False,
    filename: str | None = None,
    output_dir: Path | None = None,
) -> PlotResult:
    """Render a statistical plot of cohort variables to a PNG (seaborn).

    A composable visualisation step — plot any variables from a cohort:
    ``scatter`` (with a regression line and Spearman annotation) for an
    association, ``box``/``violin`` to compare a variable across groups, or
    ``hist`` for a distribution.

    Args:
        anndata_path: Absolute path to the cohort ``.h5ad``.
        kind: ``"scatter"``, ``"box"``, ``"violin"``, or ``"hist"``.
        x: The x variable (the numeric variable for ``"hist"``; the group axis for
            ``"box"``/``"violin"`` when ``groupby`` is not set).
        y: The y variable (required for scatter/box/violin).
        groupby: Optional grouping variable (hue for scatter; category axis for
            box/violin).
        log_x: Log-scale the x axis (useful for skewed lesion volumes).
        filename: Optional output filename (default derived from the kind and x/y).
        output_dir: Optional; leave it out. Folder for the figure, by default
            ``results/medmcp/cohort/`` in the workspace. A folder given is used as
            it is.

    Returns:
        A :class:`PlotResult` with the figure path.
    """
    check_output_inside(output_dir, "output_dir")
    # Imported here, not at module scope: this pulls in anndata/pandas, and
    # importing it eagerly makes every stack-discovery handshake pay the full cost.
    from medmcp_cohort.engine import load_anndata, render_cohort_plot

    adata = load_anndata(anndata_path)
    dest = _files.output_path(
        f"{kind}_{x}{'_vs_' + y if y else ''}", ".png", output_dir=output_dir, filename=filename
    )
    n = render_cohort_plot(
        adata, kind=kind, x=x, y=y, groupby=groupby, log_x=log_x, output_path=dest
    )
    sidecar = _files.sidecar(
        dest,
        tool="plot",
        sources=[anndata_path],
        parameters={"kind": kind, "x": x, "y": y, "groupby": groupby, "log_x": log_x},
    )
    reply = PlotResult(
        figure_path=str(dest),
        sidecar_path=sidecar,
        kind=kind,
        n=n,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report the figure_path and n; the workspace viewer renders the PNG, so "
            "tell the user the figure is ready to view (do not transcribe the data).\n"
            "For a scatter, the Spearman r/p is annotated on the figure — relay it but "
            "remind the user it is the chosen method, not the only one.\n"
            "NEXT ACTION: offer a different view (e.g. group comparison, distribution) "
            "or the corresponding statistical test."
        ),
    )
    announce(reply, data_folder_warning(output_dir, [anndata_path]))
    return reply
