"""Embeddings: cell types, gene expression, PAGA and Milo.

The coordinates and graphs come from `bixverse.pl`; nothing is computed here.
"""

import textwrap
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

import bixverse as bv
import matplotlib as mpl
import matplotlib.patheffects as pe
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import (
    Colormap,
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
    to_hex,
    to_rgb,
    to_rgba,
)
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation
from matplotlib.transforms import AffineDeltaTransform

from bixverse_plots.labels import _corner_axes, annotate_embedding
from bixverse_plots.look import (
    DOWN,
    INK,
    PALE,
    UP,
    Cells,
    Lineages,
    Scale,
    _arrange,
    _bar,
    _levels,
    _listed,
    _percent,
    _short,
    _subtitle,
    _titled,
)
from bixverse_plots.panels import _facets, _new_axes, atomic
from bixverse_plots.trends import _title

Experiment = bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells
Geom = Literal["raster", "points", "hex"]

# DIVERGING, with a middle that shows on white paper
_SIGNED = LinearSegmentedColormap.from_list(
    "bixverse_signed", [DOWN, "#8fb0c0", "#d5dadd", "#d99a9d", UP]
)


_ARROWS_IN = 0.46  # the corner arrows with a little air


def _fit(
    xy: np.ndarray, limits: np.ndarray, ax: Axes, columns: int, rows: int, room: float
) -> np.ndarray:
    """The limits again, for maps smaller than planned: the arrows keep their size."""
    figure = ax.get_figure(root=True)
    assert figure is not None
    wide, high = figure.get_size_inches()
    tall = min(1.8, (wide / columns - room) / _shape(limits), high / rows - 0.3)
    return _limits(xy, max(tall, 0.8))


def _limits(xy: np.ndarray, inches: float, pad: float = 0.03) -> np.ndarray:
    """(x0, x1, y0, y1) close around the cells, the bottom left corner left free.

    `inches` is about how tall the map will be.
    """
    if not len(xy):
        raise ValueError("No cells to draw")
    if not np.isfinite(xy).all():
        raise ValueError("A cell has no place: `dim_1` or `dim_2` is missing")
    low, high = xy.min(axis=0), xy.max(axis=0)
    span = high - low
    span[span == 0] = span.max() or 1.0
    low, high = low - pad * span, high + pad * span
    # no flatter or taller than about 5 to 3
    wide, tall = high - low
    grow = np.array([max(0.6 * tall - wide, 0), max(wide / 1.7 - tall, 0)]) / 2
    low, high = low - grow, high + grow
    tall = high[1] - low[1]
    share = _ARROWS_IN / inches
    reach = share * tall
    left = xy[xy[:, 0] < low[0] + 1.2 * reach, 1]
    under = xy[xy[:, 1] < low[1] + 1.2 * reach, 0]
    if len(left) and len(under) and (xy - low < reach).all(axis=1).any():
        # open the corner on whichever side takes less
        down = (left.min() - share * high[1]) / (1 - share)
        across = under.min() - reach
        if low[1] - down < low[0] - across:
            low[1] = min(low[1], down)
        else:
            low[0] = min(low[0], across)
    return np.array([low[0], high[0], low[1], high[1]])


def _shape(limits: np.ndarray) -> float:
    """Width over height."""
    return float((limits[1] - limits[0]) / (limits[3] - limits[2]))


def _hold(ax: Axes, limits: np.ndarray) -> None:
    """The axes takes the shape of the cells, so the frame stays close to them."""
    ax.set_aspect("equal", "box", anchor="W")  # centred, a legend can fall off
    ax.set_xlim(*limits[:2])
    ax.set_ylim(*limits[2:])


def _legend_inches(entries: list[str]) -> float:
    """The width a 6 pt legend will take beside a map 3.2 inches tall."""
    columns = -(-len(entries) // 26)
    return columns * (0.35 + max(map(len, entries)) * 6 * 0.57 / 72)


def _xy(frame: pl.DataFrame) -> np.ndarray:
    return frame.select("dim_1", "dim_2").to_numpy()


def _cloud(
    ax: Axes,
    frame: pl.DataFrame,
    colour,
    of: int | None = None,
    inches: float = 2.9,
    rasterized: bool = True,
    **style,
) -> PathCollection:
    """The cells, in an order that hides no group behind another.

    `of` is the number of cells on the whole map and `inches` its height; together
    they set the point size, so that the points cover the same share of any map.
    """
    order = np.random.default_rng(0).permutation(frame.height)
    if not isinstance(colour, str):
        colour = np.asarray(colour)[order]
    size = float(np.clip(3300 * inches**2 / max(of or frame.height, 1), 0.3, 6))
    xy = _xy(frame)[order]
    return ax.scatter(
        *xy.T, s=size, c=colour, linewidths=0, rasterized=rasterized, **style
    )


def _binned(
    cells: pl.DataFrame,
    column: str,
    limits: np.ndarray,
    bins: int,
    reduce: Callable = np.mean,
) -> pl.DataFrame:
    """One row per hexagon that has cells: its middle and its value.

    The middles are those of a grid with `bins` regular hexagons across `limits`.
    """
    if bins < 1:
        raise ValueError("`bins` must be 1 or more")
    left, right, low, high = limits
    rise = (right - left) / bins * np.sqrt(3)
    rows = int(np.ceil((high - low) / rise))
    spare = Figure().add_subplot()  # for the counting of matplotlib, never shown
    hexagons = spare.hexbin(
        *_xy(cells).T, cells[column].to_numpy(), gridsize=(bins, rows),
        extent=(left, right, low, low + rows * rise), reduce_C_function=reduce,
    )  # fmt: skip
    x, y = np.asarray(hexagons.get_offsets()).T
    return pl.DataFrame({"dim_1": x, "dim_2": y, column: hexagons.get_array()})


def _hexagons(ax: Axes, middles: pl.DataFrame, bins: int, **style) -> PolyCollection:
    """The hexagons of `_binned`, on axes that have their limits."""
    left, right = ax.get_xlim()
    half = (right - left) / bins / 2
    side = 2 * half / np.sqrt(3)
    shape = [(half, side / 2), (0, side), (-half, side / 2)]
    shape += [(-x, -y) for x, y in shape]
    hexagons = PolyCollection(
        [shape], offsets=_xy(middles), edgecolors="face", linewidths=0.1,
        offset_transform=AffineDeltaTransform(ax.transData),  # ty: ignore
        **style,
    )  # fmt: skip
    ax.add_collection(hexagons, autolim=False)
    return hexagons


def _drawn(
    cells: pl.DataFrame, geom: Geom, limits: np.ndarray, bins: int
) -> pl.DataFrame:
    """What carries a colour on a map of a gene: the cells, or hexagons of them."""
    if geom != "hex" or not cells.height:
        return cells
    return _binned(cells, "expression", limits, bins)


def _nought(cmap: str | Colormap) -> str:
    """The grey of nought: darker where the scale starts pale, so that they differ."""
    return "#bfc4c8" if cmap == "magma_r" else PALE


def _grey_foot(cmap: str) -> Colormap:
    """The scale with its lowest 5% in grey, for hexagons with a trace of a gene.

    On viridis they would have the darkest colour, the loudest one next to grey.
    """
    shades = mpl.colormaps[cmap](np.linspace(0, 1, 256))
    shades[:13] = to_rgba(_nought(cmap))
    return ListedColormap(shades)


def _gene_map(
    ax: Axes,
    drawn: pl.DataFrame,
    geom: Geom,
    bins: int,
    of: int,
    cmap: str | Colormap,
    top: float,
) -> PathCollection | PolyCollection | None:
    """The map of one gene, nought in grey. Nothing to scale gives `None`."""
    height = drawn["expression"].to_numpy()
    has = height > 0
    if geom == "hex":
        points = _hexagons(ax, drawn, bins, array=height, cmap=cmap)
        points.set_clim(0, top or 1)
        return points if has.any() else None
    raster = geom == "raster"
    _cloud(ax, drawn, _nought(cmap), of, 1.8, raster)
    if not has.any():
        return None
    return _cloud(
        ax, drawn.filter(has), height[has], of, 1.8, raster, cmap=cmap, vmin=0, vmax=top
    )


@atomic
@beartype
def embedding_plot(
    x: Cells,
    embedding: str,
    colour_by: str,
    *,
    labels: bool = False,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    cmap: Scale | Literal["diverging"] = "viridis",
    geom: Geom = "raster",
    bins: int = 60,
    ax: Axes | None = None,
) -> Axes:
    """The cells on an embedding, coloured by a column of obs.

    A text, Enum or integer column gets one colour per value and a legend with
    the cells of each; a decimal column, or one of more than 100 different whole
    numbers, gets a colour scale.

    Args:
        x: The object, or `bixverse.pl.extract_embedding_data` output.
        embedding: Name of the embedding.
        colour_by: obs column.
        labels: Also draw one boxed label per group, off the points. Where the
            names would cover more than a fifth of the map, the boxes hold numbers
            and the legend says which is which.
        lineages: Lineage name to its cell types, which sets the order and the
            colours.
        colours: Colour per value.
        cmap: Colour scale of a column that gets one. `"diverging"` is for signed
            values such as activity scores: blue below zero, grey at zero and red
            above. Both ends stop at the 98th percentile of the distance from zero.
        geom: `"raster"` draws a dot per cell, kept as a picture inside a PDF or SVG
            so that the file stays small. `"points"` keeps every dot a shape that
            Illustrator can edit. `"hex"` puts the cells in hexagons, each in
            the colour of its most common group, or of its mean for a decimal column.
        bins: Hexagons across the map.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If there is no such column, the column is empty, a cell has
            no place, `bins` is below one, or `lineages` or `colours` misses a value.

    Examples:
        >>> embedding_plot(sc, embedding="umap", colour_by="cell_type", labels=True)
        >>> embedding_plot(sc, embedding="umap", colour_by="cell_type", geom="hex")
    """
    if isinstance(x, pl.DataFrame):
        frame = x
    else:
        try:
            frame = bv.pl.extract_embedding_data(x, embedding, obs_cols=[colour_by])
        except KeyError as error:
            raise ValueError(
                f"{error.args[0]}. For the expression of a gene use `feature_plot`"
            ) from error
    if colour_by not in frame.columns:
        raise ValueError(f"Column not in frame: {colour_by}")
    column = frame[colour_by]
    number = column.dtype.is_float()
    many = column.dtype.is_integer() and column.drop_nulls().n_unique() > 100
    if many and not (colours or lineages):  # counts, not clusters
        number, frame = True, frame.with_columns(column.cast(pl.Float64))
    if number:  # a NaN has no colour, so it is not a cell drawn
        frame = frame.with_columns(pl.col(colour_by).fill_nan(None))
    cells = frame.drop_nulls(colour_by)
    name = embedding.upper()
    limits = _limits(_xy(cells), 2.9, 0.11 if labels and not number else 0.03)
    if number:
        words = colour_by.replace("_", " ")
        title = f"Mean {words}" if geom == "hex" else _titled(colour_by)
        title = textwrap.fill(title, 20, break_long_words=False)
        longest = max(map(len, title.split("\n")))
        right = max(0.65, longest * 6 * 0.57 / 72 + 0.2)
    else:
        blocks, shades = _arrange(_levels(cells[colour_by]), lineages, colours)
        order = [level for block in blocks for level in block]
        cells = cells.with_columns(
            pl.col(colour_by).cast(pl.String).cast(pl.Enum(order))
        )
        counts = dict(cells[colour_by].value_counts().iter_rows())
        right = _legend_inches([f"{v} ({counts[v]:,})" for v in order])
    said = f"{cells.height:,} cells"
    if geom == "hex":
        if number:
            middles = _binned(cells, colour_by, limits, bins)
        else:
            codes = cells.with_columns(pl.col(colour_by).to_physical())
            middles = _binned(
                codes, colour_by, limits, bins,
                lambda here: int(np.argmax(np.bincount(np.asarray(here, int)))),
            )  # fmt: skip
        said += f" in {middles.height:,} hexagons"
    if left_out := frame.height - cells.height:
        said += f"; {left_out:,} without {colour_by.replace('_', ' ')} not shown"
    # no wider than the map, or the layout would shrink the map to fit it
    wide = int(2.9 * _shape(limits) * 72 / (6 * 0.57))
    said = textwrap.fill(said, wide, break_long_words=False)
    if ax is None:
        height = 3.2 + 0.1 * said.count("\n")
        ax = _new_axes(2.9 * _shape(limits) + right, height)
    _hold(ax, limits)
    raster = geom == "raster"
    if number:
        values = (middles if geom == "hex" else cells)[colour_by].to_numpy()
        scale: dict[str, Any] = {"cmap": cmap}
        if cmap == "diverging":
            top = float(np.quantile(np.abs(values), 0.98)) or 1.0
            scale = {"cmap": _SIGNED, "norm": Normalize(-top, top)}
        if geom == "hex":
            points = _hexagons(ax, middles, bins, array=values, **scale)
        else:
            points = _cloud(ax, cells, values, rasterized=raster, **scale)
        _corner_axes(ax, name, 6)
        _bar(ax, points, title)
    else:
        if geom == "hex":
            faces = [shades[order[int(v)]] for v in middles[colour_by]]
            _hexagons(ax, middles, bins, facecolors=faces)
        else:
            _cloud(ax, cells, [shades[v] for v in cells[colour_by]], rasterized=raster)
        annotate_embedding(
            ax, cells, colour_by, labels=labels, colours=shades, name=name
        )
    return _subtitle(ax, said)


@atomic
@beartype
def feature_plot(
    x: Experiment | pl.DataFrame,
    features: str | Sequence[str],
    embedding: str = "umap",
    *,
    value: str = "expression",
    feature_labels: Mapping[str, str] | None = None,
    scale_mode: Literal["free", "shared"] = "free",
    ncol: int | None = None,
    cmap: Scale | Literal["magma_r"] = "viridis",
    split_by: str | None = None,
    geom: Geom = "raster",
    bins: int = 40,
) -> np.ndarray:
    """Expression on an embedding, one panel per gene, or other numbers from zero up.

    Cells without the gene are grey. The colours stop at the 98th percentile of
    the cells that have it, so higher cells have the top colour too.

    With `split_by` there is a row per gene and a map per level, on one colour
    scale per row. The maps describe cells pooled over donors and test nothing.

    Args:
        x: The object, or a table with a row per cell: its place, `dim_1` and
            `dim_2`, and a column per feature. `bixverse.pl.extract_feature_plot_data`
            output, the way to other modalities and layers, works too. Cells
            without a number are not drawn.
        features: Gene ids, or columns of the table, or one.
        embedding: Name of the embedding.
        value: What the numbers of a table are, such as `"score"`, for the colour
            bar. Without it they are taken for genes: in italics, with the share of
            cells that have them.
        feature_labels: Gene id to panel title. Genes left out keep their id.
        scale_mode: `"free"` gives every gene its own colour scale, `"shared"`
            one for all, so that genes compare.
        ncol: Panels per row. By default three, and two for four genes, which
            then stand two by two.
        cmap: Colour scale. `"magma_r"` runs pale to dark, for numbers where the
            high ones should stand out, such as a score.
        split_by: An obs column, such as the condition, with a map per level.
            `ncol` is then ignored, and cells without a level are not drawn. A
            frame has to have the column.
        geom: `"raster"` draws a dot per cell, kept as a picture inside a PDF or SVG
            so that the file stays small. `"points"` keeps every dot a shape that
            Illustrator can edit. `"hex"` puts the cells in hexagons, each in
            the colour of the mean of all its cells, grey below 5% of the scale.
        bins: Hexagons across the map.

    Returns:
        The plot.

    Raises:
        ValueError: If a gene is not in the frame, a number is below zero, `ncol`
            or `bins` is below one, or a frame lacks the `split_by` column.
        KeyError: If the object has no such obs column.

    Examples:
        >>> feature_plot(sc, features=["CD3D", "MS4A1", "LYZ"])
    """
    features = _listed(features)
    if isinstance(x, pl.DataFrame):
        frame = x
    else:
        extra = None if split_by is None else [split_by]
        frame = bv.pl.extract_feature_plot_data(x, features, embedding, obs_cols=extra)
    if split_by is not None:
        if split_by not in frame.columns:
            raise ValueError(f"Column not in frame: {split_by}")
        return _split_panels(
            frame, features, embedding, feature_labels, scale_mode, cmap, split_by,
            value, geom, bins,
        )  # fmt: skip
    return _panels(
        frame, features, embedding, feature_labels, scale_mode, ncol, cmap, value,
        geom, bins,
    )  # fmt: skip


def _of_genes(
    frame: pl.DataFrame, features: Sequence[str], split_by: str | None = None
) -> pl.DataFrame:
    """The rows of the genes asked for, or a `ValueError`."""
    if not {"gene", "expression"} <= {*frame.columns}:  # a column per feature
        if lost := [g for g in features if g not in frame.columns]:
            raise ValueError(f"Not in the frame: {lost}")
        kept = ["dim_1", "dim_2", *([split_by] if split_by else [])]
        # not `unpivot`, which refuses a table with a column called "gene"
        frame = pl.concat(
            frame.select(
                *kept,
                pl.lit(g).alias("gene"),
                pl.col(g).cast(pl.Float64).alias("expression"),
            )
            for g in dict.fromkeys(features)
        )
    gene_of = frame["gene"].cast(pl.String)
    if lost := [g for g in features if g not in set(gene_of)]:
        raise ValueError(f"Not in the frame: {lost}")
    value = pl.col("expression")
    every = frame.filter(gene_of.is_in(list(features)))
    every = every.with_columns(value.cast(pl.Float64).fill_nan(None))
    every = every.drop_nulls("expression")
    if (every["expression"] < 0).any():
        raise ValueError(
            "A number is below zero. Pass genes unscaled, and draw a score with "
            '`embedding_plot(..., cmap="diverging")`'
        )
    # the solver of NMF writes 1e-10 for nought
    return every.with_columns(pl.when(value > 1e-9).then(value).otherwise(0.0))


def _top(drawn: pl.DataFrame) -> float:
    """Where the colours stop: the 98th percentile of what is above nought."""
    height = drawn["expression"].to_numpy()
    return float(np.quantile(height[height > 0], 0.98)) if (height > 0).any() else 0.0


def _map_title(
    ax: Axes,
    feature: str,
    feature_labels: Mapping[str, str] | None,
    has: np.ndarray | None,
) -> Annotation:
    """The name over a map; for a gene, `has` says which cells have it."""
    if has is not None:
        _subtitle(ax, f"{_percent(float(has.mean()))} of cells")
    return ax.annotate(
        textwrap.fill(_title(feature, feature_labels), 24),
        (0, 1), (0, 4 if has is None else 12),
        "axes fraction", "offset points", va="bottom", fontsize=7,
        fontstyle="normal" if has is None else "italic",
        fontweight="bold", color=INK, annotation_clip=False,
    )  # fmt: skip


def _panels(
    frame: pl.DataFrame,
    features: Sequence[str],
    embedding: str,
    feature_labels: Mapping[str, str] | None,
    scale_mode: str,
    ncol: int | None,
    cmap: str,
    value: str,
    geom: Geom,
    bins: int,
) -> np.ndarray:
    """One map per gene, or per feature with another name for the `value`."""
    genes = value == "expression"
    if ncol is None:
        ncol = 2 if len(features) == 4 else 3
    if ncol < 1:
        raise ValueError("`ncol` must be 1 or more")
    every = _of_genes(frame, features)
    limits = _limits(_xy(every), 1.8)
    of = every["gene"].cast(pl.String)
    cells_of = {gene: every.filter(of == gene) for gene in features}
    one_bar = scale_mode == "shared" and (every["expression"] > 0).any()

    columns = min(len(features), ncol)
    shades = _grey_foot(cmap) if geom == "hex" else cmap
    # room for the bar: one for all maps, or a narrower one beside each
    room = 0.55 / columns if one_bar else 0.3 + 0.25 / columns
    width = 1.8 * _shape(limits) + room
    axes = _facets(len(features), width, 2.1, columns)
    rows = -(-len(features) // columns)
    limits = _fit(_xy(every), limits, axes[0], columns, rows, room)
    drawn = {g: _drawn(cells, geom, limits, bins) for g, cells in cells_of.items()}
    seen = pl.concat(d.select("expression") for d in drawn.values())
    shared = _top(seen) if one_bar else None
    scaled = {}  # the maps with something to scale, by their place
    for place, (ax, gene) in enumerate(zip(axes, features, strict=True)):
        cells = cells_of[gene]
        has = cells["expression"].to_numpy() > 0
        _hold(ax, limits)
        ax.axis("off")
        top = shared or _top(drawn[gene])
        points = _gene_map(ax, drawn[gene], geom, bins, cells.height, shades, top)
        if points is not None:
            scaled[place] = points
        _map_title(ax, gene, feature_labels, has if genes else None)
    _corner_axes(axes[(len(features) - 1) // columns * columns], embedding.upper(), 6)
    if shared is not None and scaled:
        scaled = {columns - 1: next(iter(scaled.values()))}
    # the name once, where nothing stands to the right
    named = max((p for p in scaled if p < columns), default=min(scaled, default=0))
    for place, points in scaled.items():
        name = f"Mean\n{value}" if geom == "hex" else _titled(value)
        name = name if place == named else ""
        bar = _bar(axes[place], points, name, ticks=[0, points.norm.vmax])
        bar.set_yticklabels(["0", _short(cast(float, points.norm.vmax))])
    return axes


def _split_panels(
    frame: pl.DataFrame,
    features: Sequence[str],
    embedding: str,
    feature_labels: Mapping[str, str] | None,
    scale_mode: str,
    cmap: str,
    split_by: str,
    value: str,
    geom: Geom,
    bins: int,
) -> np.ndarray:
    """A row per gene and a map per level of `split_by`, one scale per row."""
    genes = value == "expression"
    every = _of_genes(frame, features, split_by).drop_nulls(split_by)
    limits = _limits(_xy(every), 1.8)
    levels = _levels(every[split_by])
    columns = len(levels)
    room = 0.55 / columns
    width = 1.8 * _shape(limits) + room
    axes = _facets(len(features) * columns, width, 2.1, columns)
    limits = _fit(_xy(every), limits, axes[0], columns, len(features), room)
    level_of = pl.col(split_by).cast(pl.String)
    rows = [
        [cells.filter(level_of == level) for level in levels]
        for gene in features
        for cells in [every.filter(pl.col("gene").cast(pl.String) == gene)]
    ]
    drawn = [[_drawn(part, geom, limits, bins) for part in row] for row in rows]
    seen = [pl.concat(d.select("expression") for d in row) for row in drawn]
    shared = _top(pl.concat(seen)) if scale_mode == "shared" else None
    shades = _grey_foot(cmap) if geom == "hex" else cmap
    titled = False
    for row, gene in enumerate(features):
        top = shared or _top(seen[row])
        of = sum(part.height for part in rows[row])  # as large as without a split
        points = None
        for column, level in enumerate(levels):
            ax = axes[row * columns + column]
            has = rows[row][column]["expression"].to_numpy() > 0
            _hold(ax, limits)
            ax.axis("off")
            here = _gene_map(ax, drawn[row][column], geom, bins, of, shades, top)
            points = here or points
            title = _map_title(ax, gene, feature_labels, has if genes else None)
            ax.annotate(
                level, (1, 0), (4, 0), title, "offset points", va="bottom",
                fontsize=7, fontweight="bold", color=INK, annotation_clip=False,
            )  # fmt: skip
        if points is None or (shared is not None and titled):
            continue
        name = f"Mean\n{value}" if geom == "hex" else _titled(value)
        name = "" if titled else name
        bar = _bar(axes[row * columns + columns - 1], points, name, ticks=[0, top])
        bar.set_yticklabels(["0", _short(top)])
        titled = True
    _corner_axes(axes[-columns], embedding.upper(), 6)
    return axes


def _thick(weight):
    """Line width in points of a PAGA connectivity."""
    return 0.3 + 2.2 * weight


def _shade(weight) -> np.ndarray:
    """Darker with the connectivity, so that the strong connections lead."""
    light, dark = np.array(to_rgb("#8d969c")), np.array(to_rgb(INK))
    return light + np.clip(weight, 0, 1)[..., None] * (dark - light)


def _bend(
    ax: Axes,
    xy: np.ndarray,
    radii: np.ndarray,
    segments: np.ndarray,
    widths: np.ndarray,
) -> list[np.ndarray]:
    """The path of each connection, bowed round a node that it does not join.

    Run straight through, it reads as joining that node, or hides under the lines
    that do.
    """
    root = ax.get_figure(root=True)
    assert root is not None
    root.canvas.draw()  # the axes needs its final size
    pt = root.dpi / 72
    nodes = ax.transData.transform(xy)
    t = np.linspace(0, 1, 13)[:, None]
    paths = []
    for segment, width in zip(segments, widths, strict=True):
        start, end = ax.transData.transform(segment)
        way = end - start
        length = max(float(np.hypot(*way)), 1e-9)
        normal = np.array([-way[1], way[0]]) / length
        along = (nodes - start) @ way / length**2
        aside = (nodes - start) @ normal
        clear = (radii + width / 2 + 2.5) * pt
        hit = np.flatnonzero((along > 0.1) & (along < 0.9) & (np.abs(aside) < clear))
        if not len(hit):
            paths.append(segment)
            continue
        # a quadratic curve is 2t(1 - t) of its control offset away from the line
        bow = (clear - np.abs(aside))[hit] / (2 * along * (1 - along))[hit]
        most = np.argmax(bow)
        side = -1.0 if aside[hit][most] > 0 else 1.0
        control = (start + end) / 2 + side * bow[most] * normal
        curve = (1 - t) ** 2 * start + 2 * t * (1 - t) * control + t**2 * end
        paths.append(ax.transData.inverted().transform(curve))
    return paths


def _name_nodes(
    ax: Axes,
    xy: np.ndarray,
    radii: np.ndarray,
    names: list[str],
    segments: np.ndarray,
    widths: np.ndarray,
) -> None:
    """Each name beside its node, on no node, line or other name."""
    root = ax.get_figure(root=True)
    assert root is not None
    root.canvas.draw()  # the axes needs its final size
    pt = root.dpi / 72
    nodes = ax.transData.transform(xy)
    starts, ends = (
        ax.transData.transform(segments.reshape(-1, 2)).reshape(-1, 2, 2).swapaxes(0, 1)
    )
    # a flat line would divide by zero
    step = np.where(ends == starts, 1e-9, ends - starts)
    area = ax.get_window_extent()
    # every place within reach of a node, two points apart
    around = np.mgrid[-60:61:2, -44:45:2].reshape(2, -1).T * pt
    taken: list[tuple[np.ndarray, np.ndarray]] = []
    for i in np.argsort(-radii):
        text = ax.annotate(
            names[i], xy[i], (0, 0), textcoords="offset points", ha="center",
            va="center", fontsize=6, fontweight="bold", color=INK, zorder=5,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
        )  # fmt: skip
        box = text.get_window_extent()
        half = np.array([box.width, box.height]) / 2 + pt
        middle = nodes[i] + around
        low, high = middle - half, middle + half

        near = np.clip(nodes[None], low[:, None], high[:, None])
        near = np.linalg.norm(near - nodes[None], axis=2)
        # a thin line under a name's halo is the smallest fault
        faults = 100.0 * (near < (radii + 0.5) * pt).sum(axis=1)
        # where each line enters and leaves each box, as shares of its length
        one = (low[:, None] - starts) / step
        two = (high[:, None] - starts) / step
        enter = np.minimum(one, two).max(axis=2)
        leave = np.maximum(one, two).min(axis=2)
        faults += ((enter < np.minimum(leave, 1)) & (leave > 0)) @ widths
        for lo, h in taken:
            faults += 100 * ((low < h) & (high > lo)).all(axis=1)
        faults += 1000 * ((low < area.min) | (high > area.max)).any(axis=1)
        gap = near[:, i] / pt - radii[i]
        # nearer to another node than to its own reads as that node's name
        faults += 10 * ((near / pt - radii).min(axis=1) < np.minimum(gap, 30) - 0.5)
        # nearest first; of equals, centred below or above the node
        cost = gap + 0.02 * np.abs(around[:, 0]) / pt + 0.001 * around[:, 1] / pt
        best = np.lexsort((cost, faults))[0]
        taken.append((low[best], high[best]))
        shift = around[best] / pt
        text.set_position(tuple(shift))
        if gap[best] > 6:  # too far to read as this node's: join them
            ax.annotate(
                "", xy[i], tuple(shift), textcoords="offset points", zorder=3.5,
                arrowprops={"arrowstyle": "-", "color": INK, "linestyle": ":",
                            "lw": 0.6, "shrinkA": 5, "shrinkB": radii[i]},
            )  # fmt: skip


@atomic
@beartype
def paga_plot(
    sc: Experiment,
    paga_res: bv.traj.PagaRes,
    *,
    embedding: str = "umap",
    threshold: float = 0.1,
    labels: bool = False,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """How strongly the cell types connect, over the cells.

    A node sits at the median of its cells and grows with their number; a
    line is as thick as the connectivity, and bows round a node it does not
    join.

    Args:
        sc: The object PAGA ran on.
        paga_res: `bixverse.traj.run_paga` result.
        embedding: Name of the embedding.
        threshold: Connections below this are left out. `bixverse.pl` starts at 0.01,
            which joins almost everything.
        labels: Write each name beside its node. The legend is always there.
        lineages: Lineage name to its cell types, which sets the colours.
        colours: Colour per cell type.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If `lineages` or `colours` misses a cell type.

    Examples:
        >>> paga_plot(sc, paga_res=bv.traj.run_paga(sc, cluster_col="cell_type"))
    """
    column = str(paga_res.params["cluster_col"])
    graph = bv.pl.extract_paga_plot_data(
        sc, paga_res, embedding=embedding, threshold=threshold
    )
    cells = bv.pl.extract_embedding_data(sc, embedding, obs_cols=[column])
    nodes = graph.nodes
    names = nodes["cluster"].cast(pl.String).to_list()
    blocks, shades = _arrange(_levels(cells[column]), lineages, colours)
    counts = dict(zip(names, nodes["n_cells"].to_list(), strict=True))
    order = [v for block in blocks for v in block]
    entries = [f"{v} ({counts[v]:,})" for v in order]
    # the key to the lines stands below, so fewer to a column than elsewhere
    columns = -(-len(entries) // 18)
    limits = _limits(_xy(cells), 2.9, 0.07)
    if ax is None:
        right = columns * _legend_inches([max(entries, key=len)])
        right = max(right, _legend_inches(["Connectivity"]))
        ax = _new_axes(2.9 * _shape(limits) + right, 3.2)
    _hold(ax, limits)
    _cloud(ax, cells, [shades[v] for v in cells[column].cast(pl.String)], alpha=0.25)
    edges = graph.edges
    ends = edges.select("x", "y", "xend", "yend").to_numpy().reshape(-1, 2, 2)
    share = (nodes["n_cells"] / nodes["n_cells"].max()).to_numpy()
    size = 20 + 130 * share
    ax.scatter(
        nodes["dim_1"], nodes["dim_2"], s=size, c=[shades[n] for n in names],
        edgecolors="white", linewidths=0.7, zorder=4,
    )  # fmt: skip
    style: dict[str, Any] = {
        "handlelength": 0.9, "handleheight": 0.9, "handletextpad": 0.5,
        "labelspacing": 0.35, "alignment": "left",
    }  # fmt: skip
    if keys := [w for w in (0.2, 0.6, 1.0) if w >= threshold]:
        key = ax.legend(
            handles=[
                Line2D(
                    [], [], color=to_hex(tuple(_shade(np.asarray(w)))), lw=_thick(w),
                    label=f"{w:g}",
                )
                for w in keys
            ],
            loc="lower left", bbox_to_anchor=(1.0, 0.0), title="Connectivity", **style,
        )  # fmt: skip
        key.set_gid("key")  # not a colour of a type: `.legend()` and panels leave it
        ax.add_artist(key).set_clip_on(False)  # or the layout leaves it out
    # last: a panel reads the axes' own legend, and writes one said twice once
    ax.legend(
        handles=[
            Patch(color=shades[v], label=entry)
            for v, entry in zip(order, entries, strict=True)
        ],
        loc="upper left", bbox_to_anchor=(1.0, 1.0), ncols=columns, **style,
    )  # fmt: skip
    _corner_axes(ax, embedding.upper(), 6)
    xy = nodes.select("dim_1", "dim_2").to_numpy()
    radii = np.sqrt(size) / 2
    widths = _thick(edges["weight"].to_numpy())
    paths = _bend(ax, xy, radii, ends, widths)
    ax.add_collection(
        LineCollection(
            paths,
            linewidths=widths,
            colors=_shade(edges["weight"].to_numpy()),
            capstyle="round",
            zorder=3,
        )
    )
    _subtitle(ax, f"{cells.height:,} cells, connectivity ≥ {threshold:g}")
    if labels:
        pieces = [np.stack([path[:-1], path[1:]], axis=1) for path in paths]
        _name_nodes(
            ax,
            xy,
            radii,
            names,
            np.concatenate(pieces) if pieces else ends,
            np.repeat(widths, [len(p) for p in pieces]),
        )
    return ax
