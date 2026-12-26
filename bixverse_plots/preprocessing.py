"""Variable genes, the ones that a map is built on."""

from collections.abc import Mapping

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from bixverse_plots.de import _label_genes
from bixverse_plots.look import _open, _palette, _subtitle
from bixverse_plots.panels import _new_axes, atomic
from bixverse_plots.trends import _symbols

# what `find_hvg` ranks on, by method: its axis, the mean beside it, log scale
_RANKED = {
    "var_std": ("Standardised variance", "mean", True),
    "dispersion_scaled": ("Scaled dispersion", "mean", False),
    "dispersion": ("Dispersion", "mean", False),
    "scran_residual": ("Variance above the trend", "scran_mean", False),
}


@atomic
@beartype
def hvg_plot(
    x: bv.SingleCells | bv.MetaCells,
    *,
    n_genes: int = 10,
    feature_labels: Mapping[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Mean against variability of every gene, the variable ones in colour.

    Every dot is a gene. The coloured ones are those that `bixverse.pp.find_hvg`
    selected; the PCA, and all that follows from it, sees only them.

    Args:
        x: The object, after `bixverse.pp.find_hvg`.
        n_genes: The most variable genes to name.
        feature_labels: Gene to the name to print.
        ax: Axes to draw on, or `None` for a new figure.

    Returns:
        The plot.

    Raises:
        ValueError: If no variable genes were selected, or by a method that keeps
            no mean and variance per gene.

    Examples:
        >>> hvg_plot(sc)
    """
    picked = x.hvg if isinstance(x, bv.MetaCells) else x.map.hvg
    if picked is None or not len(picked):
        raise ValueError("No variable genes: run `bixverse.pp.find_hvg` first")
    var = x.var()
    selected = np.zeros(var.height, bool)
    selected[picked] = True
    found = [c for c, (_, mean, _) in _RANKED.items() if {c, mean} <= {*var.columns}]
    if not found:
        raise ValueError(
            f"The genes were ranked by none of {list(_RANKED)}, which this plot shows"
        )

    # var keeps the columns of every method that ran: take that of the selection
    def agrees(column: str) -> int:
        rank = var[column].fill_nan(None).rank(descending=True).fill_null(np.inf)
        return int((rank.to_numpy()[selected] <= selected.sum()).sum())

    column = max(found, key=agrees)
    rest = "residual_variance"  # of another method, without a mean
    if rest in var.columns and agrees(rest) > agrees(column):
        raise ValueError(f"The genes were ranked by `{rest}`, which has no plot")
    title, mean, log = _RANKED[column]
    across = var[mean].cast(pl.Float64).to_numpy()
    up = var[column].cast(pl.Float64).to_numpy()
    seen = np.isfinite(across) & np.isfinite(up) & (across > 0) & ((up > 0) | (not log))
    colour = _palette(1)[0]
    if ax is None:
        ax = _new_axes(2.9, 2.2)
    ax.set_xscale("log")
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for gid, here, shade in (
        ("others", ~selected, "#b6b6b0"), ("selected", selected, colour)
    ):  # fmt: skip
        ax.scatter(
            across[here & seen], up[here & seen], s=3, c=shade, linewidths=0,
            rasterized=True, gid=gid,
        )  # fmt: skip
    ax.minorticks_off()
    ax.set_xlabel("Mean counts per cell" if log else "Mean expression")
    ax.set_ylabel(title)
    _open(ax)
    _subtitle(ax, f"{selected.sum():,} of {var.height:,} genes selected")
    order = np.argsort(-np.where(seen & selected, up, -np.inf), kind="stable")
    # a negative n_genes would cut from the end and name thousands
    best = order[: max(0, min(n_genes, int((seen & selected).sum())))]
    names = _symbols([var["gene_id"][int(i)] for i in best], feature_labels)
    _label_genes(ax, list(names.values()), across, up, [colour] * var.height, best, 5)
    return ax
