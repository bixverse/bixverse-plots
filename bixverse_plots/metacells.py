"""Metacells: where they lie on the map."""

import textwrap
from collections.abc import Mapping

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from bixverse_plots.look import (
    INK,
    PALE,
    Lineages,
    Scale,
    _arrange,
    _bar,
    _levels,
    _percent,
    _subtitle,
    _titled,
)
from bixverse_plots.maps import (
    _cloud,
    _corner_axes,
    _hold,
    _legend_inches,
    _limits,
    _shape,
    _xy,
)
from bixverse_plots.panels import _new_axes, atomic

_LARGEST = 34  # square points of the metacell with the most cells
_NAMES = {"no_originating_cells": "Cells per metacell", "mc_purity": "Purity"}


@atomic
@beartype
def metacell_embedding_plot(
    x: bv.SingleCells | bv.SingleCellsSubset,
    mc: bv.MetaCells,
    colour_by: str,
    embedding: str = "umap",
    *,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    feature_labels: Mapping[str, str] | None = None,
    cmap: Scale = "viridis",
    kept: bool = False,
) -> Axes:
    """The metacells over the cells they were made of.

    Every circle is a metacell and its area the number of its cells. It stands on
    the cell of its own that is nearest to their middle, so always among its
    cells. The cells are the pale points.

    Args:
        x: The object the metacells were made from, for the embedding.
        mc: The metacells.
        colour_by: An obs column of numbers of the metacells, such as
            `mc_purity`. Or an obs column of the cells, such as the cell type: a
            metacell has the colour of most of its cells. Or a gene id, for its
            level in every metacell.
        embedding: Name of the embedding.
        lineages: Lineage name to its cell types, which sets the order and the
            colours.
        colours: Colour per cell type.
        feature_labels: Gene id to the name shown. Genes left out keep their id.
        cmap: Colour scale of numbers and genes.
        kept: Add to each entry of the legend the share of the cells of that
            type that are in a metacell whose most common label is that type.
            The cells counted are those of the type that are in any metacell.
            Only for a column of the cells.

    Returns:
        The plot.

    Raises:
        ValueError: If `colour_by` is no number of the metacells, column of the
            cells or gene, or is a number of the cells (decimal, or over 100
            different values), if `lineages` or `colours` miss a cell type, or
            `kept` is asked for a number or a gene.

    Examples:
        >>> metacell_embedding_plot(sc, mc=mc, colour_by="cell_type")
        >>> metacell_embedding_plot(sc, mc=mc, colour_by="mc_purity")
        >>> metacell_embedding_plot(sc, mc=mc, colour_by="ISG15")
    """
    table = mc.obs()
    number = colour_by in table.columns and table[colour_by].dtype.is_numeric()
    column = not number and colour_by in x.obs_columns()
    gene = not number and not column and colour_by in mc.gene_ids()
    if gene:
        table = bv.pl.extract_gene_expression(
            mc, [colour_by], obs_cols=["meta_cell_idx"]
        )
    elif not number and not column:
        raise ValueError(
            f"Not a number of the metacells, a column of the cells or gene: {colour_by}"
        )
    if kept and not column:
        raise ValueError(f"`kept` needs a column of the cells, not: {colour_by}")
    wanted = ["cell_idx", colour_by] if column else ["cell_idx"]
    cells = bv.pl.extract_embedding_data(x, embedding, obs_cols=wanted)
    of = cells[colour_by] if column else pl.Series()
    if of.dtype.is_float() or (of.dtype.is_integer() and of.n_unique() > 100):
        raise ValueError(f"A number of the cells, not of the metacells: {colour_by}")
    member = cells.join(mc.cell_assignments(), on="cell_idx")
    if not member.height:
        raise ValueError("No cell of `x` is in a metacell")
    of = pl.col("dim_1", "dim_2")
    member = member.with_columns(
        (of - of.median().over("meta_cell_idx")).name.suffix("_off")
    )
    middle = (
        member.sort(pl.col("dim_1_off") ** 2 + pl.col("dim_2_off") ** 2)
        .group_by("meta_cell_idx", maintain_order=True)
        .agg(of.first(), pl.len().alias("cells"))
        .sort("cells", descending=True)  # the small ones on top
    )
    sizes = middle["cells"].to_numpy()
    area = _LARGEST / sizes.max()
    limits = _limits(_xy(cells), 2.9)
    handles = []
    if not column:
        middle = middle.join(
            table.select("meta_cell_idx", pl.col(colour_by).alias("_value")),
            on="meta_cell_idx", maintain_order="left",
        )  # fmt: skip
        if gene:
            label = (feature_labels or {}).get(colour_by, colour_by)
        else:
            label = _NAMES.get(colour_by) or _titled(colour_by)
        title = textwrap.fill(label, 20, break_long_words=False)
        right = max(1.0, max(map(len, title.split("\n"))) * 6 * 0.57 / 72 + 0.2)
    else:
        cells = cells.drop_nulls(colour_by)
        blocks, shades = _arrange(_levels(cells[colour_by]), lineages, colours)
        order = [level for block in blocks for level in block]
        most = (
            member.drop_nulls(colour_by)
            .group_by(
                "meta_cell_idx", pl.col(colour_by).cast(pl.String).alias("_value")
            )
            .len()
            .sort("len", "_value", descending=[True, False])
            .unique("meta_cell_idx", keep="first", maintain_order=True)
        )
        middle = middle.join(
            most.select("meta_cell_idx", "_value"), on="meta_cell_idx",
            how="left", maintain_order="left",
        )  # fmt: skip
        counts = dict(middle["_value"].value_counts().iter_rows())
        said = {v: f"{counts.get(v, 0):,}" for v in order}
        heading = None
        if kept:
            own = pl.col(colour_by).cast(pl.String)
            stayed = dict(
                member.drop_nulls(colour_by)
                .join(most.select("meta_cell_idx", "_value"), on="meta_cell_idx")
                .group_by(own)
                .agg(share=(own == pl.col("_value")).mean())
                .iter_rows()
            )
            said = {v: f"{n}, {_percent(stayed.get(v, 0))}" for v, n in said.items()}
            heading = "Metacells, % of cells kept"
        names = [f"{v} ({said[v]})" for v in order]
        handles = [  # `color` is what a panel compares between plots
            Line2D([], [], marker="o", ls="", ms=4.5, color=shades[v], mec=INK,
                   mew=0.4, label=n)
            for v, n in zip(order, names, strict=True)
        ]  # fmt: skip
        # the key of the sizes stands below, so fewer to a column than elsewhere
        columns = -(-len(names) // 18)
        right = max(
            _legend_inches(["Cells per metacell"]),
            columns * _legend_inches([max(names, key=len)]),
            _legend_inches([heading or ""]),
        )
    ax = _new_axes(2.9 * _shape(limits) + right, 3.2)
    _hold(ax, limits)
    if not column:
        _cloud(ax, cells, PALE)
        points = ax.scatter(
            *_xy(middle).T, s=sizes * area, c=middle["_value"].to_numpy(), cmap=cmap,
            edgecolors=INK, linewidths=0.4, zorder=3,
        )  # fmt: skip
        if colour_by == "mc_purity" and middle["_value"].n_unique() == 1:
            points.set_clim(0, 1)  # or the bar goes past 1
        bar = _bar(ax, points, title, (1.02, 0.55, 0.025, 0.35))
        if gene:
            bar.set_title(title, fontsize=6, loc="left", pad=8, fontstyle="italic")
    else:
        tints = {v: _tint(shades[v]) for v in order}
        # polars writes a Boolean "true", Python "True"
        _cloud(ax, cells, [tints[v] for v in cells[colour_by].cast(pl.String)])
        ax.scatter(
            *_xy(middle).T, s=sizes * area, edgecolors=INK, linewidths=0.4, zorder=3,
            c=[shades.get(v, PALE) for v in middle["_value"]],
        )  # fmt: skip
    keys = np.unique(MaxNLocator(3, integer=True).tick_values(0, sizes.max()))
    keys = [int(k) for k in keys if 0 < k <= sizes.max()]
    key = ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=np.sqrt(k * area), mfc="white",
                   mec=INK, mew=0.4, label=f"{k:,}")
            for k in keys
        ],
        loc="lower left", bbox_to_anchor=(1.0, 0.0), title="Cells per metacell",
        alignment="left",
    )  # fmt: skip
    if column:  # the colours last: a panel reads the axes' own legend
        key.set_gid("key")  # `.legend()` moves the colours, not this
        ax.add_artist(key).set_clip_on(False)  # or the layout leaves it out
        ax.legend(
            handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0),
            ncols=columns, title=heading, alignment="left",
        )  # fmt: skip
    _corner_axes(ax, embedding.upper(), 6)
    return _subtitle(ax, f"{middle.height:,} metacells of {member.height:,} cells")


def _tint(colour: str) -> tuple[float, ...]:
    """The colour of the cells under a metacell of that colour."""
    return tuple(1 - 0.35 * (1 - np.array(to_rgb(colour))))
