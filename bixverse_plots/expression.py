"""A genes by cells heatmap, and two genes against each other, cell by cell.

The numbers come from `bixverse.pl`; nothing is normalised or tested here.
"""

import re
import textwrap
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, cast

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype

# shortcut: private, but it keeps the densities those of `bv.pl`
from bixverse._core.plots import _point_density
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import LogNorm
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter

from bixverse_plots.dotplot import _found, _genes, _labelled, _unit
from bixverse_plots.heatmap import _finish, _greys, _key, _marsilea
from bixverse_plots.labels import _count_legend
from bixverse_plots.look import (
    DIVERGING,
    GREY,
    PALE,
    Lineages,
    Scale,
    _arrange,
    _bar,
    _levels,
    _listed,
    _open,
    _plottable,
    _short,
    _subtitle,
    _width,
)
from bixverse_plots.maps import _legend_inches
from bixverse_plots.panels import _new_axes, atomic
from bixverse_plots.trends import _apart

if TYPE_CHECKING:
    import marsilea

_WIDTH = 4.2  # inches of the cells of a heatmap
_LINE = 7.5  # points between two names written upwards
_LEAST = 10  # cells for the mean of a sample


def _length(text: str) -> float:
    """Points that the longest line of a 6 pt text takes."""
    font = FontProperties(size=6)
    lines = text.split("\n")
    return max(TextPath((0, 0), t, prop=font).get_extents().width for t in lines)


def _layout(
    groups: list[str],
    counts: list[int],
    gaps: list[float],
    width: float,
    shown: Sequence[int | None],
) -> tuple[list[str], bool]:
    """The names with their `shown` counts, and whether they have to stand upright.

    They lie flat if all of them fit in one line, with the count below, or
    broken into two even lines. A name may reach past its block where the
    neighbour leaves room.
    """
    pairs = [(g, f"({n:,})" if n else "") for g, n in zip(groups, shown, strict=True)]
    one = [f"{g} {n}".rstrip() for g, n in pairs]
    halves = []
    for text in one:
        cuts = [i for i, c in enumerate(text) if c == " "]
        if cuts:
            cut = min(cuts, key=lambda i: max(i, len(text) - i))
            text = f"{text[:cut]}\n{text[cut + 1 :]}"
        halves.append(text)
    # where the blocks will be, in points
    total = width * 72
    blocks = np.array(counts) / sum(counts) * total * (1 - sum(gaps))
    starts = np.concatenate([[0.0], np.cumsum(blocks[:-1] + np.array(gaps) * total)])
    middles = starts + blocks / 2
    for named in (one, [f"{g}\n{n}".rstrip() for g, n in pairs], halves):
        half = np.array([_length(t) for t in named]) / 2
        apart = np.all(half[:-1] + half[1:] + 3 <= np.diff(middles))
        if apart and middles[0] - half[0] >= -4 and middles[-1] + half[-1] <= total + 8:
            return named, False
    return one, True


def _averages(
    cells: pl.DataFrame,
    genes: list[str],
    obs: list[str],
    clip: float | int | None,
    scale: bool,
) -> pl.DataFrame:
    """The mean of every sample in every cell type, sorted, and z-scored if asked.

    A sample with too few cells of a type has a row without values or `_cells`.
    """
    values = pl.col(genes).cast(pl.Float64)
    means = cells.group_by(obs).agg(values.mean(), pl.len().alias("_cells"))
    means = means.filter(pl.col("_cells") >= _LEAST)
    if not means.height:
        raise ValueError(f"No sample has {_LEAST} cells of a type")
    every = cells.select(obs[1:]).unique()
    every = every.join(means.select(obs[0]).unique(), how="cross").select(obs)
    means = every.join(means, on=obs, how="left")
    for column in obs[1:]:  # the sample first, so that the annotation leads
        order = {level: i for i, level in enumerate(_levels(means[column]))}
        means = means.sort(
            pl.col(column).cast(pl.String).replace_strict(order), maintain_order=True
        )
    if scale:
        spread = pl.when(values.std() > 0).then(values.std()).otherwise(1.0)
        means = means.with_columns((values - values.mean()) / spread)
        if clip is not None:
            means = means.with_columns(values.clip(-clip, clip))
    return means


def _height(cells: np.ndarray) -> np.ndarray:
    """How high every cell is in the genes that are highest in its cell type."""
    if not len(cells):
        return np.zeros(0)
    means = cells.mean(axis=0)
    return cells[:, means >= means.max() - 0.5 * np.ptp(means)].mean(axis=1)


def _meshes(figure: Any) -> list[QuadMesh]:
    """The blocks of tiles, from left to right."""
    tiles = (
        m for m in figure.findobj() if isinstance(m, QuadMesh) and m.get_rasterized()
    )
    return sorted(tiles, key=lambda m: cast(Any, m).axes.get_window_extent().x0)


def _blanks(meshes: list[QuadMesh]) -> None:
    """A dotted line down every column without values, as white is also zero."""
    for mesh in meshes:
        empty = np.ma.getmaskarray(np.ma.asarray(mesh.get_array())).all(axis=0)
        for i in np.flatnonzero(empty):
            cast(Any, mesh).axes.axvline(
                i + 0.5, color=GREY, linewidth=0.6, linestyle=(0, (1, 2))
            )


def _names(board: Any, names: list[str], upright: bool) -> None:
    """Every cell type above its block, with a leader where there is no room."""
    canvas: Axes = board.get_ax("names")
    canvas.set_axis_off()
    figure = canvas.get_figure(root=True)
    assert figure is not None
    tiles = [cast(Any, m).axes.get_window_extent() for m in _meshes(canvas.figure)]
    # the gene blocks share their columns
    middles = np.unique([round(box.x0 + box.width / 2, 3) for box in tiles])
    box = canvas.get_window_extent()
    width = box.width / figure.dpi * 72
    height = box.height / figure.dpi * 72
    wanted = (middles - box.x0) / figure.dpi * 72
    at = _apart(wanted, _LINE, -np.inf, width) if upright else wanted
    moved = np.abs(at - wanted) > 0.5
    foot = 9 / height if moved.any() else 0.0
    for name, here, there, shifted in zip(names, wanted, at, moved, strict=True):
        if shifted:
            canvas.plot(
                [here / width, there / width],
                [0, foot * 0.9],
                transform=canvas.transAxes,
                color=GREY,
                linewidth=0.4,
                clip_on=False,
            )
        canvas.text(
            there / width,
            foot,
            name,
            transform=canvas.transAxes,
            rotation=90 if upright else 0,
            ha="center",
            va="bottom",
            fontsize=6,
        )


@atomic
@beartype
def heatmap_plot(
    x: bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells | pl.DataFrame,
    features: str | Sequence[str] | None = None,
    grouping_variable: str | None = None,
    *,
    average_by: str | None = None,
    annotation: str | None = None,
    feature_labels: Mapping[str, str] | None = None,
    feature_grouping: Mapping[str, str] | None = None,
    scale: bool = True,
    value: str = "expression",
    clip: float | int | None = 2.5,
    max_cells_per_group: int | None = 200,
    seed: int = 42,
    show_feature_labels: bool | None = None,
    group_order: Sequence[str] | None = None,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    cmap: Scale = "viridis",
) -> "marsilea.Heatmap":
    """Genes by cells, or by samples, blocked by cell type.

    Every column is one cell. No more than `max_cells_per_group` cells of a
    type are drawn, taken at random, so that rare types stay visible; how many
    is written beside each name. If every type is cut to the same number, that
    is said once, under the plot. Inside a type the cells are ordered by the
    genes that are highest there.

    With `average_by`, every column is the mean of one sample in one cell type,
    which shows whether all samples agree. A sample with fewer than ten cells of
    a type keeps its column there, white with a dotted line, and a type that no
    sample has ten cells of is left out and named under the plot.

    With `scale`, colours are z-scores over all columns, blue below the mean of
    the gene and red above.

    Args:
        x: The object, or `bv.pl.extract_gene_expression` output with the
            grouping column.
        features: Gene ids, top to bottom. Defaults to the keys of
            `feature_grouping`, or to every gene of a frame.
        grouping_variable: obs column with the cell type.
        average_by: obs column with the sample, for one column per sample
            instead of per cell.
        annotation: obs column, such as the condition, shown as a grey strip
            over the tiles. It sorts the columns inside each cell type.
        feature_labels: Gene id to the name shown. Genes left out keep their id.
        feature_grouping: Gene id to the name of its block.
        scale: z-score every gene. A frame is drawn as it is, so say whether
            it holds z-scores; with `average_by` it holds expression.
        value: What the numbers of a frame are, for the colour bar without `scale`.
        clip: Where the colours of z-scores stop.
        max_cells_per_group: Cells drawn per group at most; `None` for all.
        seed: Seed of the draw.
        show_feature_labels: Gene names; `None` shows up to 80.
        group_order: The cell types from left to right.
        lineages: Lineage name to its cell types, which sets the order and
            the colours.
        colours: Colour per cell type.
        cmap: Colour scale without `scale`.

    Returns:
        The plot. Its `.ax` is the Marsilea board.

    Raises:
        ValueError: If a gene or column is missing, there are no cells, values
            are not finite, a frame has no negative value though `scale` is on,
            a gene has no block, or `group_order` or `colours` miss a cell type.

    Examples:
        >>> heatmap_plot(sc, ["CD3D", "MS4A1", "LYZ"], "cell_type")
        >>> heatmap_plot(sc, genes, "cell_type", average_by="sample")
    """
    if grouping_variable is None:
        raise ValueError("grouping_variable is needed")
    features = None if features is None else _listed(features)
    if features is None:
        features = list(feature_grouping or ())
        if not features and isinstance(x, pl.DataFrame):
            others = ("cell_id", grouping_variable, average_by, annotation)
            features = [
                c for c in x.columns if c not in others and x[c].dtype.is_numeric()
            ]
    if not features:
        raise ValueError("features are needed")
    if max_cells_per_group is not None and max_cells_per_group < 1:
        raise ValueError("max_cells_per_group must be at least 1")
    genes, blocks = _genes(features, feature_grouping)
    obs = [c for c in (grouping_variable, average_by, annotation) if c is not None]
    obs = list(dict.fromkeys(obs))
    if isinstance(x, pl.DataFrame):
        cells = x
    else:
        cells = bv.pl.extract_gene_expression(
            x,
            genes,
            obs_cols=obs,
            scale=scale and average_by is None,
            clip=None if clip is None else float(clip),
        )
    _found(genes, cells.columns)
    if missing := [c for c in obs if c not in cells.columns]:
        raise ValueError(f"Columns not in frame: {missing}")
    cells = cells.drop_nulls(obs)
    if not cells.height:
        raise ValueError(f"No cells with a value in all of: {obs}")
    if average_by is not None:
        before = _levels(cells[grouping_variable])
        cells = _averages(cells, genes, obs, clip if scale else None, scale)
        max_cells_per_group = None
    blank = np.zeros(cells.height, bool)
    if average_by is not None:
        blank = cells["_cells"].is_null().to_numpy()
    groups = _levels(cells[grouping_variable])
    lost = [] if average_by is None else [t for t in before if t not in groups]
    families, fill = _arrange(groups, lineages, colours)
    order = list(fill)
    if group_order is not None:
        if sorted(group_order) != sorted(groups):
            raise ValueError(f"`group_order` must hold each of: {groups}")
        order = list(group_order)

    of = cells[grouping_variable].cast(pl.String).to_numpy()
    rng = np.random.default_rng(seed)
    kept = []
    for group in order:
        rows = np.flatnonzero(of == group)
        if max_cells_per_group is not None and len(rows) > max_cells_per_group:
            rows = np.sort(rng.choice(rows, max_cells_per_group, replace=False))
        kept.append(rows)
    marks = None if annotation is None else cells[annotation]
    shades = (
        {}
        if marks is None
        else dict(zip(_levels(marks), _greys(marks.n_unique()), strict=True))
    )
    table = cells.select(pl.col(genes).cast(pl.Float64)).to_numpy()
    taken = np.concatenate(kept)
    if not np.isfinite(table[taken[~blank[taken]]]).all():
        raise ValueError("Missing or infinite expression values")
    rank = np.zeros(len(of), int)
    if marks is not None:
        places = {level: i for i, level in enumerate(shades)}
        rank = marks.cast(pl.String).replace_strict(places).to_numpy()
    if average_by is None:
        kept = [rows[np.lexsort((-_height(table[rows]), rank[rows]))] for rows in kept]
    columns = np.concatenate(kept)
    values = table[columns].T
    if (
        scale
        and average_by is None
        and isinstance(x, pl.DataFrame)
        and values.min() >= 0 < values.max()
    ):
        raise ValueError(
            "The frame holds no z-scores: extract it with scale=True, or pass "
            "scale=False here"
        )

    shown = _labelled(genes, feature_labels)
    sizes = np.array([len(rows) for rows in kept])
    if scale:
        top = float(clip if clip is not None else np.nanmax(np.abs(values))) or 1.0
        low, colour_map = -top, DIVERGING
        over = clip is not None and np.nanmax(np.abs(values)) >= clip
        key = f"z-score\nclipped at ±{clip:g}" if over else "z-score"
    else:
        top = float(np.nanmax(values)) or 1.0
        low, colour_map, key = (
            min(0.0, float(np.nanmin(values))),
            colormaps[cmap],
            value,
        )
    labelled = len(genes) <= 80 if show_feature_labels is None else show_feature_labels
    lineage = {t: i for i, family in enumerate(families) for t in family}
    gaps = [0.012 if lineage[a] != lineage[b] else 0.004 for a, b in pairwise(order)]

    named, upright = [], False
    drawn = len(columns) < len(of)
    # one count for all is said once, under the plot
    capped = drawn and bool((sizes == max_cells_per_group).all())
    plain = capped or average_by is not None
    counts = [None if plain else int(n) for n in sizes]

    # names of more than 80 genes need a taller plot to stay apart
    tallest = max(6.0, 0.075 * len(genes)) if labelled else 6.0
    ma, mp = _marsilea()

    def build(wider: float = 0, taller: float = 0):
        nonlocal named, upright
        width = max(_WIDTH + wider, 1.0)
        named, upright = _layout(order, sizes.tolist(), gaps, width, counts)
        if upright:
            head = (max(map(_length, named)) + 13) / 72
        else:
            head = 0.23 if any("\n" in n for n in named) else 0.13
        board = ma.Heatmap(
            values,
            cmap=colour_map.with_extremes(bad="white"),
            vmin=low,
            vmax=top,
            label=key,
            cbar_kws=_key([low, (low + top) / 2, top], FuncFormatter(_short)),
            rasterized=True,
            width=width,
            height=max(min(max(0.6, 0.16 * len(genes)), tallest) + taller, 0.3),
        )
        board.set_margin(0.03)  # the default leaves 5 mm of white all round
        of_column = np.repeat(order, sizes)
        if len(order) > 1:
            board.group_cols(of_column, order=order, spacing=gaps)
        if marks is not None:
            over = marks.cast(pl.String).to_numpy()[columns]
            key_of = {"title": annotation, "title_fontproperties": {"size": 6}}
            strip = mp.Colors(over[None], palette=shades, label="", legend_kws=key_of)
            board.add_top(strip, size=0.07, pad=0.03)
        strip = mp.Colors(of_column[None], palette=fill)
        board.add_top(strip, size=0.07, pad=0.03, legend=False)
        board.add_canvas("top", name="names", size=head, pad=0.02)
        if blocks:
            of_row = np.repeat(list(blocks), [len(v) for v in blocks.values()])
            if len(blocks) > 1:
                board.group_rows(of_row, order=list(blocks), spacing=0.012)
        if labelled:
            # italic is for genes, not for NMF programmes
            programmes = all(re.fullmatch(r"comp_\d+", g) for g in genes)
            style = "normal" if programmes else "italic"
            names = mp.Labels(shown, align="right", fontsize=6, fontstyle=style)
            board.add_left(names, pad=0.03)
        if blocks:
            props = {"fontsize": 6}
            board.add_left(mp.Chunk(list(blocks), props=props, rotation=0), pad=0.08)
        note = ""
        if average_by is not None:
            note = (
                f"one column per {average_by} with at least {_LEAST} cells, their mean"
            )
        if blank.any():
            note = (
                f"one column per {average_by}, the mean of its cells; "
                f"dotted: fewer than {_LEAST} cells"
            )
        if drawn:
            most = "" if capped else "at most "
            note = (
                f"{most}{max_cells_per_group:,} {_unit(x)} per group, drawn at random"
            )
        if lost:
            note += f"; none for {', '.join(lost)}"
        if note:
            board.add_title(bottom=note, fontsize=5.5, color=GREY, pad=0.03)
        return board

    board = _finish(build)
    _names(board, named, upright)
    _blanks(_meshes(board.get_ax("names").figure))
    return board


def _counts(ax: Axes, line: str) -> None:
    """The counts in one grey line, folded where it is wider than plot and key."""
    _subtitle(ax, line)
    text = ax.texts[-1]
    root = ax.get_figure(root=True)
    assert root is not None
    root.canvas.draw()  # the room needs the final axes size
    boxes = [ax.get_window_extent()]
    boxes += [b for bar in ax.child_axes if (b := bar.get_tightbbox()) is not None]
    if legend := ax.get_legend():
        boxes.append(legend.get_window_extent())
    room = (max(b.x1 for b in boxes) - boxes[0].x0) / root.dpi
    if _width([line]) > room:
        text.set_text(textwrap.fill(line, 30))


@atomic
@beartype
def feature_scatter_plot(
    x: bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells | pl.DataFrame,
    feature_1: str | None = None,
    feature_2: str | None = None,
    *,
    geom: Literal["density", "hex"] = "density",
    colour_by: str | None = None,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    remove_zeros: bool = True,
    smoothness: float | int = 0.5,
    bins: int = 40,
    feature_labels: Mapping[str, str] | None = None,
    cmap: Scale = "viridis",
    ax: Axes | None = None,
) -> Axes:
    """Two genes against each other, one point per cell or binned in hexagons.

    A grey line says how many cells express both genes, out of all cells. With
    `geom="density"` the colour is how crowded the plot is around a cell, with
    `"hex"` the number of cells in a hexagon, on a log scale. With `colour_by` it
    is the cell type, and the key says how many cells of each are drawn.

    Args:
        x: The object, or `bv.pl.extract_feature_pair` output.
        feature_1: Gene on the x axis. The axis label for a frame.
        feature_2: Gene on the y axis, as `feature_1`.
        geom: `"density"` or `"hex"`.
        colour_by: obs column, such as the cell type, to colour the points by.
            Cells without a value are pale grey. A frame must hold the column.
        lineages: Lineage name to its cell types, which sets the order and the
            colours of `colour_by`.
        colours: Colour per value of `colour_by`.
        remove_zeros: Leave out the cells with neither gene.
        smoothness: Bandwidth of the density, as in `bv.pl`, whose default of
            10 hides where the cells are.
        bins: Hexagons across.
        feature_labels: Gene id to the name shown. Genes left out keep their id.
        cmap: Colour scale.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a gene or column is missing, `colour_by` comes with
            hexagons, or `lineages` or `colours` misses a value.
        KeyError: If the object has no such obs column.

    Examples:
        >>> feature_scatter_plot(sc, "CD14", "LYZ", geom="hex")
        >>> feature_scatter_plot(sc, "NKG7", "GNLY", colour_by="cell_type")
    """
    if colour_by is not None and geom == "hex":
        raise ValueError("A hexagon has many cells: colour_by needs points, not hex")
    obs = [] if colour_by is None else [colour_by]
    if isinstance(x, pl.DataFrame):
        frame = x
    else:
        if feature_1 is None or feature_2 is None:
            raise ValueError("feature_1 and feature_2 are needed")
        try:
            frame = bv.pl.extract_feature_pair(x, feature_1, feature_2, obs_cols=obs)
        except ValueError as error:  # bixverse does not say which gene
            raise ValueError(f"{error} Genes: {[feature_1, feature_2]}") from error
    columns = ("feature_1", "feature_2")
    frame = _plottable(frame, (*columns, *obs), columns)
    u, v = (frame[c].to_numpy().astype(float) for c in columns)
    either, both = (u > 0) | (v > 0), (u > 0) & (v > 0)
    names = [feature_1 or columns[0], feature_2 or columns[1]]
    names = _labelled(names, feature_labels)
    counted = f"{both.sum():,} of {len(u):,} {_unit(x)} express both"
    names = [textwrap.fill(n, 24) for n in names]
    width = 3.2
    if colour_by is not None:
        kind = frame[colour_by].cast(pl.String)
        families, shades = _arrange(_levels(frame[colour_by]), lineages, colours)
        if remove_zeros:
            kind = kind.filter(either)
        drawn = dict(kind.value_counts().iter_rows())
        levels = [t for family in families for t in family if t in drawn]
        width = 2.6 + _legend_inches([f"{t} ({drawn[t]:,})" for t in levels])
    if remove_zeros:
        u, v = u[either], v[either]

    ax = ax or _new_axes(width, 2.7)
    ax.set_box_aspect(1)
    limits = []
    for values in (u, v):
        low = float(values.min(initial=0.0))
        high = float(values.max(initial=0.0)) or 1.0
        pad = 0.03 * (high - low)
        limits.append((low - pad, high + pad))
    where: dict[str, Any] = {"where": (1.04, 0.0, 0.04, 0.4)}
    if colour_by is not None and len(u):
        order = np.random.default_rng(0).permutation(len(u))  # no type hides another
        faces = np.array([shades.get(t, PALE) for t in kind])
        ax.scatter(
            u[order],
            v[order],
            c=faces[order].tolist(),
            s=4,
            linewidths=0,
            rasterized=True,
        )
        _count_legend(ax, kind, levels, shades, 6)
    elif geom == "density" and len(u):
        # one cell has no spread to estimate a density from
        density = np.ones(1)
        if len(u) > 1:
            density = _point_density(u, v, float(smoothness))
        order = np.argsort(density, kind="stable")  # crowded ones on top
        points = ax.scatter(
            u[order],
            v[order],
            c=density[order],
            cmap=cmap,
            s=4,
            linewidths=0,
            rasterized=True,
        )
        ends = [float(np.min(density)), float(np.max(density))]
        if ends[0] < ends[1]:
            bar = _bar(ax, points, "density", ticks=ends, **where)
            bar.set_yticklabels(["low", "high"])
    elif len(u):
        points = ax.hexbin(
            u,
            v,
            gridsize=bins,
            cmap=cmap,
            norm=LogNorm(vmin=1),
            mincnt=1,
            linewidths=0,
            extent=(*limits[0], *limits[1]),
        )
        points.set_rasterized(True)
        most = int(np.asarray(points.get_array()).max())
        if most > 1:
            if most < 10:  # no power of ten above 1 to tick
                where["ticks"] = [1, most]
            _bar(ax, points, f"{_unit(x)} per\nhexagon", format="%g", **where)
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    ax.set_xlabel(names[0], fontstyle="italic")
    ax.set_ylabel(names[1], fontstyle="italic")
    _open(ax)
    _counts(ax, counted)
    return ax
