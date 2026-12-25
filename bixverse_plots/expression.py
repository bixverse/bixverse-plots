"""A genes by cells heatmap.

The numbers come from `bixverse.pl`; nothing is normalised or tested here.
"""

import re
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype

# shortcut: private, but it keeps the densities those of `bv.pl`
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter

from bixverse_plots.dotplot import _found, _genes, _labelled, _unit
from bixverse_plots.heatmap import _finish, _greys, _key, _marsilea
from bixverse_plots.look import (
    DIVERGING,
    GREY,
    Lineages,
    Scale,
    _arrange,
    _levels,
    _listed,
    _short,
    _titled,
)
from bixverse_plots.panels import atomic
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
    groupby: str | None = None,
    *,
    sample_key: str | None = None,
    annotation_key: str | None = None,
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

    With `sample_key`, every column is the mean of one sample in one cell type,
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
        groupby: obs column with the cell type.
        sample_key: obs column with the sample, for one column per sample
            instead of per cell.
        annotation_key: obs column, such as the condition, shown as a grey strip
            over the tiles. It sorts the columns inside each cell type.
        feature_labels: Gene id to the name shown. Genes left out keep their id.
        feature_grouping: Gene id to the name of its block.
        scale: z-score every gene. A frame is drawn as it is, so say whether
            it holds z-scores; with `sample_key` it holds expression.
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
        >>> heatmap_plot(sc, features=["CD3D", "MS4A1", "LYZ"], groupby="cell_type")
        >>> heatmap_plot(sc, features=genes, groupby="cell_type", sample_key="sample")
    """
    if groupby is None:
        raise ValueError("groupby is needed")
    if features is None:
        features = list(feature_grouping or ())
        if not features and isinstance(x, pl.DataFrame):
            others = ("cell_id", groupby, sample_key, annotation_key)
            features = [
                c for c in x.columns if c not in others and x[c].dtype.is_numeric()
            ]
    features = _listed(features)
    if not features:
        raise ValueError("features are needed")
    if max_cells_per_group is not None and max_cells_per_group < 1:
        raise ValueError("max_cells_per_group must be at least 1")
    genes, blocks = _genes(features, feature_grouping)
    obs = [c for c in (groupby, sample_key, annotation_key) if c is not None]
    obs = list(dict.fromkeys(obs))
    if isinstance(x, pl.DataFrame):
        cells = x
    else:
        cells = bv.pl.extract_gene_expression(
            x,
            genes,
            obs_cols=obs,
            scale=scale and sample_key is None,
            clip=None if clip is None else float(clip),
        )
    _found(genes, cells.columns)
    if missing := [c for c in obs if c not in cells.columns]:
        raise ValueError(f"Columns not in frame: {missing}")
    cells = cells.drop_nulls(obs)
    if not cells.height:
        raise ValueError(f"No cells with a value in all of: {obs}")
    if sample_key is not None:
        before = _levels(cells[groupby])
        cells = _averages(cells, genes, obs, clip if scale else None, scale)
        max_cells_per_group = None
    blank = np.zeros(cells.height, bool)
    if sample_key is not None:
        blank = cells["_cells"].is_null().to_numpy()
    groups = _levels(cells[groupby])
    lost = [] if sample_key is None else [t for t in before if t not in groups]
    families, fill = _arrange(groups, lineages, colours)
    order = list(fill)
    if group_order is not None:
        if sorted(group_order) != sorted(groups):
            raise ValueError(f"`group_order` must hold each of: {groups}")
        order = list(group_order)

    of = cells[groupby].cast(pl.String).to_numpy()
    rng = np.random.default_rng(seed)
    kept = []
    for group in order:
        rows = np.flatnonzero(of == group)
        if max_cells_per_group is not None and len(rows) > max_cells_per_group:
            rows = np.sort(rng.choice(rows, max_cells_per_group, replace=False))
        kept.append(rows)
    marks = None if annotation_key is None else cells[annotation_key]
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
    if sample_key is None:
        kept = [rows[np.lexsort((-_height(table[rows]), rank[rows]))] for rows in kept]
    columns = np.concatenate(kept)
    values = table[columns].T
    if (
        scale
        and sample_key is None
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
        key = f"Z-score\nclipped at ±{clip:g}" if over else "Z-score"
    else:
        top = float(np.nanmax(values)) or 1.0
        low, colour_map, key = (
            min(0.0, float(np.nanmin(values))),
            colormaps[cmap],
            _titled(value),
        )
    labelled = len(genes) <= 80 if show_feature_labels is None else show_feature_labels
    lineage = {t: i for i, family in enumerate(families) for t in family}
    gaps = [0.012 if lineage[a] != lineage[b] else 0.004 for a, b in pairwise(order)]

    named, upright = [], False
    drawn = len(columns) < len(of)
    # one count for all is said once, under the plot
    capped = drawn and bool((sizes == max_cells_per_group).all())
    plain = capped or sample_key is not None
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
            key_of = {
                "title": _titled(str(annotation_key)),
                "title_fontproperties": {"size": 6},
            }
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
        if sample_key is not None:
            words = sample_key.replace("_", " ")
            note = f"Mean per {words}, \u2265 {_LEAST} cells"
        if blank.any():
            note = f"Mean per {words}; dotted: < {_LEAST} cells"
        if drawn:
            most = "" if capped else "Up to "
            note = f"{most}{max_cells_per_group:,} random {_unit(x)} per group"
        if lost:
            note += f"; none for {', '.join(lost)}"
        if note:
            board.add_title(bottom=note, fontsize=5.5, color=GREY, pad=0.03)
        return board

    board = _finish(build)
    _names(board, named, upright)
    _blanks(_meshes(board.get_ax("names").figure))
    return board
