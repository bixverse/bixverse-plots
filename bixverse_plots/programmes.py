"""Heatmaps of gene programmes: which ones recur, and which genes they weigh.

They need the extra: `pip install "bixverse-plots[heatmap]"`.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from scipy.cluster.hierarchy import (
    cut_tree,
    leaves_list,
    linkage,
    optimal_leaf_ordering,
)
from scipy.spatial.distance import squareform

from bixverse_plots.heatmap import _finish, _greys, _key, _marsilea
from bixverse_plots.look import GREY, INK, Scale, _colours, _levels, _width
from bixverse_plots.panels import atomic
from bixverse_plots.trends import _apart, _symbols, _title

if TYPE_CHECKING:
    import marsilea


def _table(weights: pl.DataFrame) -> tuple[list[str], np.ndarray]:
    """The programmes and their weights, genes by programmes."""
    # gene ids may be numbers too, such as Entrez
    programmes = [
        c for c, d in weights.schema.items() if d.is_numeric() and c != "gene_id"
    ]
    if "gene_id" not in weights.columns or not programmes:
        raise ValueError("`weights` needs `gene_id` and one column per programme")
    table = weights.select(programmes).cast(pl.Float64).to_numpy()
    if not np.isfinite(table).all():
        raise ValueError("Missing or infinite weights")
    return programmes, table


def _each(of: Mapping[str, str], programmes: list[str], what: str) -> np.ndarray:
    """`of` for every programme, in order."""
    if missing := [p for p in programmes if p not in of]:
        raise ValueError(f"No {what} for: {missing}")
    return np.array([str(of[p]) for p in programmes])


@atomic
@beartype
def program_similarity_plot(
    weights: pl.DataFrame,
    grouping: Mapping[str, str] | int,
    *,
    annotation: Mapping[str, str] | None = None,
    annotation_title: str = "",
    samples: Mapping[str, str] | None = None,
    n_genes: int = 50,
    n_labels: int = 3,
    feature_labels: Mapping[str, str] | None = None,
    colours: Mapping[str, str] | None = None,
    cmap: Scale = "magma",
) -> "marsilea.Heatmap":
    """Programmes against programmes, coloured by the top genes they share.

    A dark block is one programme found again and again: in many samples, called a
    meta-programme, or in many runs of a consensus NMF. Beside each block are the
    genes that set it apart from the others.

    The colour is the Jaccard index of the top genes of two programmes: the number
    they have in common over the number in either. Programmes are ordered by
    average linkage of it.

    Args:
        weights: `gene_id` and one column per programme, for instance the
            `bixverse.nmf.get_w` tables of every sample joined on `gene_id`.
        grouping: Programme to the name of its block. Or a number, to cut the
            tree into that many blocks, called MP1, MP2 and so on.
        annotation: Programme to its condition, as a grey strip. It suits a few levels;
            use `samples` for donors.
        annotation_title: Title of the key of that strip.
        samples: Programme to its sample or donor. Each block then says in how
            many of them it was found.
        n_genes: The top genes to compare.
        n_labels: Genes named beside each block; 0 for none.
        feature_labels: Gene id to the name shown.
        colours: Colour per block.
        cmap: Colour scale, drawn from pale to dark.

    Returns:
        The plot. Its `.ax` is the Marsilea board.

    Raises:
        ValueError: If there are fewer than two programmes, one has no block, the
            number of blocks does not fit, or `colours`, `annotation` or `samples`
            miss one.

    Examples:
        >>> program_similarity_plot(weights, grouping=8)
        >>> program_similarity_plot(weights, grouping=meta_programme_of)
    """
    programmes, table = _table(weights)
    count = len(programmes)
    if count < 2:
        raise ValueError("A similarity needs at least two programmes")
    if not 0 < n_genes <= len(table):
        raise ValueError(f"`n_genes` must be from 1 to {len(table)}")
    top = np.zeros(table.shape, dtype=bool)
    np.put_along_axis(top, np.argsort(-table, axis=0, kind="stable")[:n_genes], True, 0)
    top &= table > 1e-6  # the solver writes 1e-10 for none
    both = top.T.astype(float) @ top
    size = np.diag(both)
    shared = both / np.maximum(size[:, None] + size - both, 1)
    np.fill_diagonal(shared, 1)
    apart = squareform(1 - shared, checks=False)
    tree = optimal_leaf_ordering(linkage(apart, "average"), apart)
    leaves = leaves_list(tree)
    if isinstance(grouping, int):
        if not 1 <= grouping <= count:
            raise ValueError(f"`grouping` must be from 1 to {count}")
        cut = cut_tree(tree, grouping)[:, 0]
        number = {c: i + 1 for i, c in enumerate(dict.fromkeys(cut[leaves]))}
        block = np.array([f"MP{number[c]}" for c in cut])
    else:
        block = _each(grouping, programmes, "block")
    place = np.argsort(leaves)
    names = sorted(set(block), key=lambda b: place[block == b].mean())
    order = np.array(
        sorted(range(count), key=lambda i: (names.index(block[i]), place[i]))
    )
    fill = dict(zip(names, _colours(names, colours), strict=True))

    # what a block weighs and no other does
    length = np.linalg.norm(table, axis=0)
    unit = table / np.where(length > 0, length, 1)
    means = np.stack([unit[:, block == b].mean(axis=1) for b in names], axis=1)
    genes = weights["gene_id"].cast(pl.String).to_list()
    short = _symbols(genes, feature_labels)
    own = {}
    for i, name in enumerate(names):
        others = np.delete(means, i, axis=1).max(axis=1, initial=0)
        best = np.argsort(others - means[:, i], kind="stable")[:n_labels]
        own[name] = ", ".join(short[genes[g]] for g in best)

    marks = shades = None
    if annotation is not None:
        marks = _each(annotation, programmes, "annotation")
        levels = _levels(pl.Series(marks))
        shades = dict(zip(levels, _greys(len(levels)), strict=True))
    found = None
    if samples is not None:
        of_all = _each(samples, programmes, "sample")
        total = len(set(of_all))
        found = {b: f"{len(set(of_all[block == b]))}/{total} samples" for b in names}
    # a line for every block named beside it
    side = max(min(max(1.6, 0.04 * count), 3.4), (8.5 * len(names) + 6) / 72)
    beside = 0.25 + _width([f"{b}  {g}" for b, g in own.items()])
    if found is not None:
        beside += 4 / 72 + _width(list(found.values()))
    ma, mp = _marsilea()

    def build(wider: float = 0, taller: float = 0):
        board = ma.Heatmap(
            shared[np.ix_(order, order)], cmap=f"{cmap}_r", vmin=0, vmax=1,
            label=f"Jaccard, top\n{n_genes} genes", cbar_kws=_key([0, 0.5, 1]),
            rasterized=True, width=max(side + wider, 0.6),
            height=max(side + taller, 0.6),
        )  # fmt: skip
        board.set_margin(0.03)
        of = block[order]
        if len(names) > 1:
            board.group_cols(of, order=names, spacing=0.006)
            board.group_rows(of, order=names, spacing=0.006)
        if marks is not None:
            key = {"title": annotation_title, "title_fontproperties": {"size": 6}}
            strip = mp.Colors(marks[order][None], palette=shades, legend_kws=key)
            board.add_top(strip, size=0.07, pad=0.03)
        # on top only where no other strip would sit under it
        bare = marks is None and found is None
        for add in (board.add_top, board.add_left) if bare else (board.add_left,):
            strip = mp.Colors(of[None], palette=fill)
            add(strip, size=0.07, pad=0.03, legend=False)
        board.add_canvas("right", name="names", size=beside, pad=0.02)
        return board

    board = _finish(build)
    sizes = np.array([(block == name).sum() for name in names])
    _beside(board.get_ax("names"), names, own, found, sizes, fill)
    return board


def _beside(
    canvas: Axes,
    names: list[str],
    genes: Mapping[str, str],
    found: Mapping[str, str] | None,
    sizes: np.ndarray,
    fill: Mapping[str, str],
) -> None:
    """The name and genes of every block, level with it where there is room.

    `found` is what follows them, in grey.
    """
    canvas.set_axis_off()
    figure = canvas.get_figure(root=True)
    assert figure is not None
    box = canvas.get_window_extent()
    width, height = (v / figure.dpi * 72 for v in (box.width, box.height))
    gap = 0.006 * height
    tall = sizes / sizes.sum() * (height - gap * (len(sizes) - 1))  # of every block
    middles = np.cumsum(tall + gap) - gap - tall / 2
    at = _apart(middles, 8.5, 3, height - 3)
    for name, here, there in zip(names, middles, at, strict=True):
        canvas.plot(
            [2 / width, 9 / width], [1 - here / height, 1 - there / height],
            transform=canvas.transAxes, color=fill[name], linewidth=0.8, clip_on=False,
        )  # fmt: skip
        text = canvas.annotate(
            name, (11 / width, 1 - there / height), xycoords="axes fraction",
            va="center", fontsize=6, fontweight="bold", color=INK,
            annotation_clip=False,
        )  # fmt: skip
        named = canvas.annotate(
            genes[name], (1, 0.5), (4, 0), xycoords=text, textcoords="offset points",
            va="center", fontsize=6, fontstyle="italic", color=INK,
            annotation_clip=False,
        )  # fmt: skip
        if found is not None:
            canvas.annotate(
                found[name], (1, 0.5), (4, 0), xycoords=named if genes[name] else text,
                textcoords="offset points", va="center", fontsize=6, color=GREY,
                annotation_clip=False,
            )  # fmt: skip


@atomic
@beartype
def program_heatmap_plot(
    weights: pl.DataFrame,
    *,
    n_genes: int = 8,
    titles: Mapping[str, str] | None = None,
    feature_labels: Mapping[str, str] | None = None,
    colours: Mapping[str, str] | None = None,
    cmap: Scale = "magma",
) -> "marsilea.Heatmap":
    """The top genes of every programme, and what the other programmes weigh them.

    One row per programme, one column per gene. A gene is dark where its weight is
    highest, so a gene that belongs to one programme is dark once and a shared one
    several times. A gene in several tops is shown in the programme that weighs it
    most, so a programme can have fewer than `n_genes` of its own, or more.

    The names never touch, so many programmes need a smaller `n_genes` to stay on
    a page: 20 programmes with 8 genes are about 16 inches wide.

    Args:
        weights: `bixverse.nmf.get_w` output: `gene_id` and one column per
            programme.
        n_genes: Top genes per programme.
        titles: Programme column to the name shown.
        feature_labels: Gene id to the name shown.
        colours: Colour per programme column.
        cmap: Colour scale, drawn from pale to dark.

    Returns:
        The plot. Its `.ax` is the Marsilea board.

    Raises:
        ValueError: If there is no `gene_id` or no programme column, a weight is
            not finite, `n_genes` is below 1, or `colours` misses a programme.

    Examples:
        >>> program_heatmap_plot(weights=bv.nmf.get_w(res))
    """
    programmes, table = _table(weights)
    if n_genes < 1:
        raise ValueError("`n_genes` must be at least 1")
    genes = weights["gene_id"].cast(pl.String).to_list()
    short = _symbols(genes, feature_labels)
    order = np.argsort(-table, axis=0, kind="stable")[:n_genes]
    listed = np.unique(order)
    home = table.argmax(axis=1)
    of = [[g for g in order[:, j] if home[g] == j] for j in range(len(programmes))]
    # a gene in a top whose home does not list it
    for g in listed:
        if g not in of[home[g]]:
            of[home[g]].append(g)
    for j, own in enumerate(of):
        own.sort(key=lambda g: -table[g, j])
    columns = [g for own in of for g in own]
    highest = table[columns].max(axis=1, keepdims=True)
    share = (table[columns] / np.where(highest > 0, highest, 1)).T
    shown = [_title(p, titles) for p in programmes]
    fill = _colours(programmes, colours)
    blocks = np.repeat(programmes, [len(own) for own in of])
    present = [p for p, own in zip(programmes, of, strict=True) if own]
    # past 5.4 inches the tiles stay as wide as their names need
    wide = max(min(0.115 * len(columns), 5.4), 0.102 * len(columns))
    ma, mp = _marsilea()

    def build(wider: float = 0, taller: float = 0):
        board = ma.Heatmap(
            share, cmap=f"{cmap}_r", vmin=0, vmax=1,
            label="Weight\n(gene max = 1)", cbar_kws=_key([0, 0.5, 1]),
            rasterized=True, linewidth=0.3, linecolor="white",
            width=max(wide + wider, 0.6),
            height=max(0.16 * len(programmes) + taller, 0.3),
        )  # fmt: skip
        board.set_margin(0.03)
        if len(present) > 1:
            board.group_cols(blocks, order=present, spacing=0.006)
        palette = dict(zip(programmes, fill, strict=True))
        strip = mp.Colors(blocks[None], palette=palette)
        board.add_top(strip, size=0.07, pad=0.03, legend=False)
        beside = mp.Colors(programmes, palette=palette)
        board.add_left(beside, size=0.07, pad=0.03, legend=False)
        board.add_left(mp.Labels(shown, align="right", fontsize=6), pad=0.03)
        names = [short[genes[g]] for g in columns]
        board.add_bottom(
            mp.Labels(names, align="top", fontsize=5.5, fontstyle="italic"), pad=0.03
        )
        return board

    return _finish(build)
