"""Marker dot plot.

Cell types are rows and genes columns. The numbers come from
`bixverse.pl`; nothing is normalised or tested here.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import cast

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import (
    Affine2D,
    Affine2DBase,
    ScaledTranslation,
    Transform,
    blended_transform_factory,
)

from bixverse_plots.look import (
    Lineages,
    Scale,
    _arrange,
    _hairlines,
    _levels,
    _listed,
    _plottable,
    _rail,
    _short,
    _width,
)
from bixverse_plots.panels import _new_axes, atomic

_DOT = 62  # area in pt^2 of a dot for 100 %
_COLUMN, _ROW = 0.17, 0.22  # inches per gene and per row

Source = bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells | pl.DataFrame


def _genes(
    features: Sequence[str], grouping: Mapping[str, str] | None
) -> tuple[list[str], dict[str, list[str]]]:
    """The genes in drawing order, each once, and the genes of every block."""
    features = list(dict.fromkeys(features))
    if grouping is None:
        return features, {}
    if lost := [g for g in features if g not in grouping]:
        raise ValueError(f"No block in `feature_grouping` for: {lost}")
    blocks = {name: [] for name in dict.fromkeys(grouping[g] for g in features)}
    for gene in features:
        blocks[grouping[gene]].append(gene)
    return [g for members in blocks.values() for g in members], blocks


def _found(genes: Sequence[str], present: Iterable[str]) -> None:
    """`bv.pl` only warns about a gene it lacks and draws the rest."""
    have = set(present)
    if lost := [g for g in genes if g not in have]:
        raise ValueError(f"Genes not found: {lost}")


def _labelled(genes: Sequence[str], labels: Mapping[str, str] | None) -> list[str]:
    """What the genes are called on the plot."""
    return [(labels or {}).get(g, g) for g in genes]


def _rows(
    groups: list[str],
    means: np.ndarray,
    blocks: dict[str, list[str]],
    group_order: Sequence[str] | None,
) -> list[int]:
    """Which group goes on which row.

    With blocks, a group sits with the block it is highest in, so that the
    markers run down the diagonal. A group under half of every gene's maximum
    goes last.
    """
    if group_order is not None:
        if sorted(group_order) != sorted(groups):
            raise ValueError(f"`group_order` must hold each of: {groups}")
        return [groups.index(g) for g in group_order]
    if not blocks:
        return list(range(len(groups)))
    spread = np.ptp(means, axis=0)
    scaled = (means - means.min(axis=0)) / np.where(spread == 0, 1, spread)
    ends = np.cumsum([len(v) for v in blocks.values()])
    parts = np.split(scaled, ends[:-1], axis=1)
    score = np.stack([part.mean(axis=1) for part in parts], axis=1)
    block = np.where(score.max(axis=1) < 0.5, len(parts), score.argmax(axis=1))
    # inside a block, by where along the genes the group peaks
    weight = scaled.sum(axis=1)
    centre = scaled @ np.arange(scaled.shape[1]) / np.where(weight == 0, 1, weight)
    return np.lexsort((centre, block)).tolist()


def _axes(
    ax: Axes | None,
    columns: int,
    rows: list[str],
    blocks: dict[str, list[str]],
) -> Axes:
    if ax is not None:
        return ax
    names = max(1.1, _width(rows))  # inches of the longest cell type
    # upright names of blocks stand on top of all that
    head = 0.045 * max(map(len, blocks)) if _upright(blocks) else 0.0
    # never under 2.2, which the keys need
    size = (1.2 + names + _COLUMN * columns, max(2.2, 0.8 + _ROW * len(rows)))
    ax = _new_axes(size[0], size[1] + head)
    if size[1] > 0.8 + _ROW * len(rows):  # few rows: do not stretch them
        # the axes get what the names and keys leave; a shape, not a height,
        # because the layout decides the width
        width = size[0] - _width(rows) - 1.3  # 1 of it for the keys
        ax.set_box_aspect(len(rows) * _ROW / width)
        ax.set_anchor("N")
    return ax


def _frame(ax: Axes, names: list[str], height: float, style: str = "italic") -> None:
    """Names along the bottom, in italics for genes, row 0 on top, no box."""
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_xticks(range(len(names)), names, rotation=90, fontstyle=style)
    ax.tick_params(length=0, labelsize=6)
    ax.minorticks_off()
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _bracket(ax: Axes, name: str, first: float, last: float, rotation: int = 0) -> None:
    """A named bracket above the columns `first` to `last`.

    Its height is in points, so that it stays on the page when rows are tall.
    """

    # x in data, y in points above the top of the axes
    top = ScaledTranslation(0, 1, cast("Affine2DBase", ax.transAxes))
    points = Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans + top
    above = blended_transform_factory(ax.transData, points)
    ax.plot(
        [first, first, last, last],
        [3, 6, 6, 3],
        transform=above,
        color="black",
        linewidth=0.6,
        clip_on=False,
    )
    ax.text(
        (first + last) / 2,
        8.5,
        name,
        transform=above,
        rotation=rotation,
        ha="center",
        va="bottom",
        fontsize=6,
    )


def _cell_types(
    ax: Axes, names: list[str], colours: dict[str, str], families: list[list[str]]
) -> None:
    """The rail, with a line between lineages where the rows keep them together."""
    rows = {name: float(i) for i, name in enumerate(names)}
    _rail(ax, rows, colours)
    if [t for family in families for t in family] == names:
        _hairlines(ax, families, rows)


def _upright(blocks: dict[str, list[str]]) -> bool:
    """All stand up when one name is wider than its genes."""
    return any(len(n) * 3.1 > len(v) * _COLUMN * 72 + 6 for n, v in blocks.items())


def _block_brackets(ax: Axes, blocks: dict[str, list[str]]) -> None:
    upright = _upright(blocks)
    start = 0
    for name, members in blocks.items():
        last = start + len(members) - 0.65
        _bracket(ax, name, start - 0.35, last, rotation=90 if upright else 0)
        start += len(members)


def _unit(x: Source) -> str:
    """What one of the object's columns of counts is."""
    return "metacells" if isinstance(x, bv.MetaCells) else "cells"


def _colour_key(
    ax: Axes, norm: Normalize, cmap: str | Colormap, title: str
) -> Transform:
    """An upright colour bar right of the axes. Returns the corner it hangs from."""
    figure = ax.figure
    # inches from the top right of the axes, which the layout may still resize
    top = ScaledTranslation(1, 1, cast("Affine2DBase", ax.transAxes))
    corner = figure.dpi_scale_trans + top
    bar = ax.inset_axes((0.15, -0.72, 0.09, 0.5), transform=corner)
    low, high = cast("float", norm.vmin), cast("float", norm.vmax)
    keys = figure.colorbar(
        ScalarMappable(norm, cmap),
        cax=bar,
        ticks=[low, (low + high) / 2, high],
        format=FuncFormatter(_short),
    )
    keys.minorticks_off()
    keys.outline.set_visible(False)
    bar.tick_params(labelsize=5, length=1.5)
    bar.set_title(title, fontsize=6, loc="left")
    return corner


def _dots(
    ax: Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    pct: np.ndarray,
    colour: np.ndarray,
    cmap: str | Colormap,
    title: str,
    unit: str,
    limits: tuple[float, float] | None = None,
) -> None:
    """The dots and their two keys, to the right of the axes."""
    low, high = limits or (
        min(0.0, float(np.min(colour))),
        float(np.max(colour)) or 1.0,
    )
    norm = Normalize(low, high)
    ax.scatter(
        xs,
        ys,
        s=_DOT * pct / 100,  # a fixed scale, so that plots compare
        c=colour,
        cmap=cmap,
        norm=norm,
        edgecolors="#999999",  # so that pale dots are still seen
        linewidths=0.3,
        clip_on=False,
    )
    corner = _colour_key(ax, norm, cmap, title)
    shares = (25, 50, 75, 100)
    handles = [
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=np.sqrt(_DOT * p / 100),
            color="#8c8c8c",
            markeredgewidth=0,
        )
        for p in shares
    ]
    ax.legend(
        handles,
        [str(p) for p in shares],
        title=f"% of {unit}",
        loc="upper left",
        bbox_to_anchor=(0.15, -0.92),  # the left edge of the colour bar
        bbox_transform=corner,
        borderaxespad=0,
        borderpad=0,
        alignment="left",
        handlelength=1.6,  # as wide as the largest dot
        frameon=False,
        fontsize=5,
        labelspacing=0.7,
    )


@atomic
@beartype
def dot_plot(
    x: Source,
    features: str | Sequence[str] | None = None,
    groupby: str | None = None,
    *,
    feature_labels: Mapping[str, str] | None = None,
    feature_grouping: Mapping[str, str] | None = None,
    group_order: Sequence[str] | None = None,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    cmap: Scale = "viridis",
    ax: Axes | None = None,
) -> Axes:
    """Marker genes by cell type: size the percent expressing, colour the mean.

    With `feature_grouping` the genes are blocked and bracketed, and the cell
    types are ordered so that the markers run down the diagonal. The strip
    beside each name has the colour the embedding gives that cell type.

    Args:
        x: The object, or `bv.pl.extract_dot_plot_data` output.
        features: Gene ids, left to right. Defaults to the keys of
            `feature_grouping`; for a frame to all its genes, in that order.
        groupby: obs column with the cell type. Not needed for a
            frame.
        feature_labels: Gene id to the name shown, for instance symbols for
            Ensembl ids. Genes left out keep their id.
        feature_grouping: Gene id to the name of its block, as in
            `bv.pl.dot_plot`.
        group_order: The cell types from top to bottom.
        lineages: Lineage name to its cell types, which sets the row order and
            the colours.
        colours: Colour per cell type.
        cmap: Colour scale of the expression.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a gene is not found or has no block, or `group_order`
            or `colours` miss a cell type.

    Examples:
        >>> markers = {"CD3D": "T cells", "MS4A1": "B cells"}
        >>> dot_plot(sc, groupby="cell_type",
        ...          feature_grouping=markers)
    """
    if isinstance(x, pl.DataFrame):
        frame = _plottable(
            x,
            ("gene", "group", "mean_exp", "pct_exp", "scaled_exp"),
            ("mean_exp", "pct_exp", "scaled_exp"),
        ).drop_nulls("group")
        present = frame["gene"].unique(maintain_order=True).cast(pl.String).to_list()
        blocked = list(feature_grouping or ())  # the frame's genes, in this order
        features = _listed(features or ()) or sorted(
            present, key=lambda g: blocked.index(g) if g in blocked else len(blocked)
        )
        _found(features, present)
        frame = frame.filter(pl.col("gene").cast(pl.String).is_in(list(features)))
    else:
        features = _listed(features or ()) or list(feature_grouping or ())
        if not features or groupby is None:
            raise ValueError("features and groupby are needed")
        # each once: bixverse cannot make an Enum of a gene named twice
        frame = bv.pl.extract_dot_plot_data(x, list(dict.fromkeys(features)), groupby)
        _found(features, frame["gene"].cast(pl.String))
    genes, blocks = _genes(features, feature_grouping)
    groups = _levels(frame["group"])
    names = frame.select(pl.col("gene", "group").cast(pl.String))
    at = (
        [groups.index(g) for g in names["group"]],
        [genes.index(g) for g in names["gene"]],
    )
    pct, colour, mean = (np.zeros((len(groups), len(genes))) for _ in range(3))
    pct[at] = frame["pct_exp"].to_numpy()
    colour[at] = frame["scaled_exp"].to_numpy()
    mean[at] = frame["mean_exp"].to_numpy()

    families, strip = _arrange(groups, lineages, colours)
    if lineages and group_order is None:
        group_order = list(strip)
    order = _rows(groups, mean, blocks, group_order)
    scaled = not np.allclose(mean, colour)
    ax = _axes(ax, len(genes), groups, blocks)
    shown = _labelled(genes, feature_labels)
    _frame(ax, shown, len(groups))
    xs, ys = np.meshgrid(np.arange(len(genes)), np.arange(len(groups)))
    _dots(
        ax,
        xs.ravel(),
        ys.ravel(),
        pct[order].ravel(),
        colour[order].ravel(),
        cmap,
        "Mean expression,\nscaled per gene" if scaled else "Mean\nexpression",
        _unit(x),
    )
    _cell_types(ax, [groups[i] for i in order], strip, families)
    _block_brackets(ax, blocks)
    return ax


def _density(values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """`violinplot`'s Gaussian KDE, on 512 bins so that 500k cells are quick."""
    if np.ptp(values) == 0:
        return (at == values[0]).astype(float)
    counts, edges = np.histogram(values, 512)
    middles = (edges[:-1] + edges[1:]) / 2
    width = len(values) ** -0.2 * values.std(ddof=1)  # Scott's rule, as violinplot
    return np.exp(-0.5 * ((at[:, None] - middles) / width) ** 2) @ counts
