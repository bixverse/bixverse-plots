"""Flow between labellings, gene trends and gene programmes.

The numbers come from `bixverse` or are counts of its `obs` table.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import cast

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator

from bixverse_plots.look import (
    GREY,
    HAIR,
    INK,
    Cells,
    Lineages,
    _arrange,
    _from_edge,
    _levels,
    _listed,
    _obs,
    _palette,
    _percent,
    _plottable,
    _subtitle,
    _width,
)
from bixverse_plots.panels import _facets, _new_axes, atomic


def _titled(column: str, titles: Mapping[str, str] | None) -> str:
    """The name the reader sees: given, or the column name in words."""
    if titles and column in titles:
        return titles[column]
    words = column.replace("_", " ")
    return words[:1].upper() + words[1:]


def _symbols(
    genes: Sequence[str], feature_labels: Mapping[str, str] | None
) -> dict[str, str]:
    """Gene id to the name shown: no Ensembl suffix, unless two ids share a symbol."""
    short = {g: re.sub(r"_ENS[A-Z]*G\d{11}$", "", g) for g in genes}
    seen = Counter(short.values())
    out = {g: s if seen[s] == 1 else g for g, s in short.items()}
    return out | dict(feature_labels or {})


def _title(programme: str, titles: Mapping[str, str] | None) -> str:
    """`comp_01` of bixverse is Programme 1."""
    number = re.fullmatch(r"comp_(\d+)", programme)
    name = f"Programme {int(number[1])}" if number else programme
    return (titles or {}).get(programme, name)


def _apart(wanted: np.ndarray, room: float, low: float, high: float) -> np.ndarray:
    """Places near `wanted` (ascending), at least `room` apart, inside the limits."""
    out = np.maximum(wanted, low)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + room)
    for i in range(len(out) - 1, -1, -1):
        out[i] = min(out[i], high if i == len(out) - 1 else out[i + 1] - room)
    return out


def _branches(
    names: list[str], lineages: Lineages | None, colours: Mapping[str, str] | None
) -> tuple[list[list[str]], dict[str, str]]:
    """`_arrange`, but the sixth colour is not the ink of the start."""
    if lineages is None and colours is None:
        swap = {"#394a55": "#7b8690", "#7b8690": "#394a55"}
        colours = {
            n: swap.get(c, c) for n, c in zip(names, _palette(len(names)), strict=True)
        }
    return _arrange(names, lineages, colours)


@atomic
@beartype
def flow_plot(
    x: Cells,
    before: str,
    after: str,
    *,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    titles: Mapping[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """How the cells of one labelling spread over another, as ribbons.

    For instance clusters against annotated cell types. A ribbon is as thick as
    the cells it carries and has the colour of the group it ends in. The cells of
    each group stand in grey beside its name. The left groups are ordered so that
    few ribbons cross. Cells with a gap in either
    column are left out, also of the count at the top.

    Args:
        x: The object, or its `obs` table.
        before: obs column on the left.
        after: obs column on the right.
        lineages: Lineage name to its cell types, which sets the order and the
            colours of `after`.
        colours: Colour per value of `after`, as passed to the embedding.
        titles: Column name to the title over its side.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column is missing, `before` is `after`, no cell has
            both, or `lineages` or `colours` misses a value.

    Examples:
        >>> flow_plot(sc, "leiden", "cell_type")
    """
    if before == after:
        raise ValueError("`before` and `after` need two different columns")
    obs = _obs(x, [before, after])
    if obs.is_empty():
        raise ValueError(f"No cells with both {before!r} and {after!r}")
    left = _levels(obs[before])
    blocks, shades = _arrange(_levels(obs[after]), lineages, colours)
    right = [name for block in blocks for name in block]
    fill = [shades[name] for name in right]
    table = np.zeros((len(left), len(right)))
    counts = obs.group_by(before, after).len()
    # as `_levels` writes them: polars says "true" where Python says "True"
    for a, b, n in counts.with_columns(pl.col(before, after).cast(pl.String)).rows():
        table[left.index(a), right.index(b)] = n
    # the left groups in the order of where they go, so that few ribbons cross
    order = np.argsort(table @ np.arange(len(right)) / table.sum(axis=1), kind="stable")
    left, table = [left[i] for i in order], table[order]

    counts_left = [f"{n:,.0f}" for n in table.sum(axis=1)]
    counts_right = [f"{n:,.0f}" for n in table.sum(axis=0)]
    # inches beside the ribbons: the names, a column of counts and the bold title
    pad, between = 0.09, 6 / 72
    name_left, name_right = _width(left), _width(right)
    wide_left, wide_right = (
        max(
            pad + names + between + _width(numbers) + 0.15,
            len(_titled(column, titles)) * 0.6 * 7 / 72,
        )
        for names, numbers, column in (
            (name_left, counts_left, before),
            (name_right, counts_right, after),
        )
    )
    ribbons = 1.8
    height = max(2.6, 0.17 * max(len(left), len(right)) + 0.6)
    if ax is None:
        ax = _new_axes(wide_left + ribbons + wide_right, height)

    total = table.sum()
    gap = 0.015 * total
    # more air where the lineage changes
    lineage = [i for i, block in enumerate(blocks) for _ in block]
    air_left = np.full(len(left) - 1, gap)
    air_right = gap * (1 + 2 * np.diff(lineage))
    tallest = total + max(air_left.sum(), air_right.sum())

    def tops(sizes: np.ndarray, air: np.ndarray) -> np.ndarray:
        """Where every block starts, both columns centred on each other."""
        before_it = np.r_[0, np.cumsum(sizes[:-1] + air)]
        return (tallest - total - air.sum()) / 2 + before_it

    start = tops(table.sum(axis=1), air_left)
    end = tops(table.sum(axis=0), air_right)
    used_left, used_right = start.copy(), end.copy()
    for i in range(len(left)):
        for j in range(len(right)):
            if not (n := table[i, j]):
                continue
            a, b = used_left[i], used_right[j]
            used_left[i] += n
            used_right[j] += n
            points = [
                (0, a), (0.5, a), (0.5, b), (1, b),
                (1, b + n), (0.5, b + n), (0.5, a + n), (0, a + n), (0, a),
            ]  # fmt: skip
            codes = [Path.MOVETO, *[Path.CURVE4] * 3, Path.LINETO, *[Path.CURVE4] * 3]
            ax.add_patch(
                PathPatch(
                    Path(points, [*codes, Path.CLOSEPOLY]),
                    facecolor=fill[j],
                    edgecolor="none",
                    alpha=0.45,
                )
            )

    # the names and counts stand outside the axes, in points from the bars, so that
    # only the ribbons give way where there is less room than asked for
    bar = 0.07 / ribbons
    ax.set_xlim(-bar, 1 + bar)
    ax.set_ylim(1.02 * tallest, -0.13 * tallest)
    ax.axis("off")
    # a line of 6 pt names, in cells; the margin covers what the layout takes
    room = 7.5 / (height * 72 * 0.85) * 1.15 * tallest
    greys = ["#999999"] * len(left)
    # how far from its bar a column of counts ends: they line up on the right
    out_left = pad + name_left + between
    out_right = pad + name_right + between + _width(counts_right)
    for names, numbers, out, sizes, starts, edge, side, shade, column in (
        (left, counts_left, out_left, table.sum(1), start, 0.0, -1, greys, before),
        (right, counts_right, out_right, table.sum(0), end, 1.0, 1, fill, after),
    ):
        for top, n, colour in zip(starts, sizes, shade, strict=True):
            ax.fill_between(
                [edge - bar, edge] if side < 0 else [edge, edge + bar],
                top,
                top + n,
                color=colour,
                linewidth=0,
            )
        middles = starts + sizes / 2
        beside = _from_edge(ax, edge)
        places = _apart(middles, room, -0.03 * tallest, 1.01 * tallest)
        for name, number, middle, place in zip(
            names, numbers, middles, places, strict=True
        ):
            at = side * pad * 72
            if abs(place - middle) > 0.2 * room:  # moved off its block: lead to it
                ax.plot(
                    [0, at - side * 2],
                    [middle, place],
                    transform=beside,
                    clip_on=False,
                    color=HAIR,
                    linewidth=0.5,
                )
            ax.text(
                at,
                place,
                name,
                transform=beside,
                ha="left" if side > 0 else "right",
                va="center",
                fontsize=6,
            )
            ax.text(
                side * out * 72,
                place,
                number,
                transform=beside,
                ha="right",
                va="center",
                fontsize=6,
                color=GREY,
            )
        ax.text(
            edge,
            -0.06 * tallest,
            _titled(column, titles),
            ha="right" if side < 0 else "left",
            va="bottom",
            fontsize=7,
            fontweight="bold",
        )
    ax.text(
        0.5,
        -0.06 * tallest,
        f"{total:,.0f} cell" + ("" if total == 1 else "s"),
        ha="center",
        va="bottom",
        fontsize=6,
        color=GREY,
    )
    return ax


@atomic
@beartype
def gene_trend_plot(
    trends: "bv.traj.GeneTrendsRes | pl.DataFrame",
    genes: str | Sequence[str] | None = None,
    *,
    x: bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells | None = None,
    fate: bv.traj.PalantirRes | None = None,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    feature_labels: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Expression along pseudotime, one panel per gene and one line per branch.

    Draws the fits of `bixverse.traj.run_gene_trends`; nothing is smoothed here,
    and a fitted curve can dip below zero. Each branch has its own colour and
    line style. A dot marks where each branch ends. bixverse gives no uncertainty
    for the fits, so none is drawn. A gene id such as `CCL5_ENSG00000161570` is
    shown as `CCL5`, as in `program_plot`.

    With `x` and `fate` the cells are drawn behind the curves instead: one row
    per gene and one column per branch, each with the cells the fit was made on.
    A row has one y scale that reaches its highest cell. The line of dots at 0 is
    cells without a count of the gene; they pull the fit down, so the curve runs
    below the cells that express it. Each panel says what share of its cells has
    the gene. Name a few genes.

    Args:
        trends: Its result, or the `trends` frame of it. The result also tells
            the cells of each branch and what was fitted.
        genes: The genes to draw, in this order. Defaults to all of them.
        x: The object the trends were fitted on, to draw its cells.
        fate: The result of `bixverse.traj.run_palantir`, for their pseudotime.
        lineages: Lineage name to its branches, which sets the order and the
            colours.
        colours: Colour per branch.
        feature_labels: Gene id to panel title.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or gene is missing, nothing is finite, or
            `lineages` or `colours` misses a branch. With cells: if only one of
            `x` and `fate` is given, `trends` is a frame or was fitted on imputed
            values, or `x`, `fate` and `trends` share no cell.

    Examples:
        >>> res = bv.traj.run_palantir(sc, "cell_0001")
        >>> trends = bv.traj.run_gene_trends(sc, res, features=["GATA1", "MPO"])
        >>> gene_trend_plot(trends)
        >>> gene_trend_plot(trends, ["GATA1", "MPO"], x=sc, fate=res)
    """
    if (x is None) != (fate is None):
        raise ValueError("Cells behind the curves need both `x` and `fate`")
    if x is not None:
        if isinstance(trends, pl.DataFrame):
            raise ValueError("`x` needs the result of `run_gene_trends`, not its frame")
        if trends.params["use_magic"]:
            raise ValueError("Cells cannot be drawn behind fits of imputed values")
    cells: Mapping[str, int] = {}
    what = "Fitted expression"
    if isinstance(trends, pl.DataFrame):
        frame = trends
    else:
        frame = trends.trends
        cells = trends.run_info["n_cells"]  # ty: ignore[invalid-assignment]
        source = "imputed" if trends.params["use_magic"] else "normalised"
        what = f"Fitted {source} expression"
    columns = ("branch", "gene", "pseudotime", "expression")
    # the names come from all rows, so that a gene of gaps only keeps its panel
    drawn = _plottable(frame, columns, columns[2:])
    if drawn.is_empty():
        raise ValueError("The trends hold no finite pseudotime and expression")
    text = pl.col("branch", "gene").cast(pl.String)
    frame, drawn = frame.with_columns(text), drawn.with_columns(text)
    known = frame["gene"].unique(maintain_order=True).to_list()
    genes = _listed(genes or known)
    if lost := [g for g in genes if g not in known]:
        raise ValueError(f"Not in the trends: {lost}")
    found = frame["branch"].unique(maintain_order=True).to_list()
    blocks, shades = _branches(found, lineages, colours)
    branches = [b for block in blocks for b in block]
    names = [f"{b} ({cells[b]:,} cells)" if b in cells else b for b in branches]
    end = float(drawn["pseudotime"].max())  # ty: ignore[invalid-argument-type]
    titles = _symbols(known, feature_labels)
    if x is not None and fate is not None:
        chosen = cast("bv.traj.GeneTrendsRes", trends).branch_cells
        return _behind(x, fate, chosen, drawn, genes, branches, shades, titles)

    across = min(len(genes), 4)
    longest = max(len(titles[g]) for g in genes)
    each = max(2.4 if across == 1 else 1.75, 0.055 * longest)
    across = min(across, max(1, int(7.2 // each)))
    # as many to a row of the legend as fit over the panels; each further row
    # makes the panels' row taller, not the panels smaller
    fit = int(each * across * 72 / (max(map(len, names)) * 3.4 + 28))
    in_row = max(1, min(fit, len(branches)))
    above = 0.13 * (-(-len(branches) // in_row) - 1)
    rows = -(-len(genes) // across)
    axes = _facets(len(genes), each, 1.6 + above / rows, across)
    for ax, gene in zip(axes, genes, strict=True):
        of_gene = drawn.filter(gene=gene)
        low, high = of_gene["expression"].min(), of_gene["expression"].max()
        for i, (branch, name) in enumerate(zip(branches, names, strict=True)):
            line = of_gene.filter(branch=branch).sort("pseudotime")
            colour = shades[branch]
            # the style too: teal and plum look alike to many readers, and in grey
            ax.plot(
                line["pseudotime"],
                line["expression"],
                color=colour,
                linestyle=("-", "--", ":", "-.")[i % 4],
                label=name,
            )
            if line.height:
                ax.scatter(*line.select(columns[2:]).row(-1), s=12, color=colour)
        high = float(high) if high and high > 0 else 1.0  # ty: ignore
        low = min(float(low or 0.0), 0.0)  # ty: ignore
        ax.set_ylim(low - 0.06 * (high - low), high + 0.08 * (high - low))
        ax.set_xlim(-0.03 * end, 1.05 * end)
        ax.hlines(0, *ax.get_xlim(), color=HAIR, linewidth=0.5, zorder=0)
        # pseudotime of bixverse runs from 0 to 1
        ax.xaxis.set_major_locator(MaxNLocator(2, steps=[1, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        ax.set_title(titles[gene], fontstyle="italic")
        ax.spines[["top", "right"]].set_visible(False)
        ax.minorticks_off()
    figure = axes[0].figure
    figure.supylabel(what, fontsize=7)
    figure.supxlabel(
        "Pseudotime from the start cell" if across > 1 else "Pseudotime from start",
        fontsize=7,
    )
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=in_row,
        frameon=False,
    )
    return axes


def _behind(
    x: bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells,
    fate: bv.traj.PalantirRes,
    chosen: Mapping[str, Sequence[str]],
    drawn: pl.DataFrame,
    genes: list[str],
    branches: list[str],
    shades: Mapping[str, str],
    titles: Mapping[str, str],
) -> np.ndarray:
    """`gene_trend_plot` with cells: a row per gene and a column per branch."""
    values = bv.pl.extract_gene_expression(x, genes)
    # unknown genes are dropped with a warning only
    if lost := [g for g in genes if g not in values.columns]:
        raise ValueError(f"Not in `x`: {lost}")
    cells = values.join(fate.pseudotime, on="cell_id")
    of_branch = {
        b: cells.filter(pl.col("cell_id").is_in(list(chosen[b]))) for b in branches
    }
    if all(of.is_empty() for of in of_branch.values()):
        raise ValueError("`x`, `fate` and `trends` share no cell")
    across = len(branches)
    each = max(1.6, 1.3 * _width(branches) + 0.1)  # wider for long branch names
    axes = _facets(len(genes) * across, each, 1.35, across)
    end = float(drawn["pseudotime"].max())  # ty: ignore[invalid-argument-type]
    for row, gene in enumerate(genes):
        of_gene = drawn.filter(gene=gene)
        of_row = [of[gene] for of in of_branch.values()] + [of_gene["expression"]]
        high = max(float(v.max() or 0) for v in of_row) or 1.0  # ty: ignore
        low = min(float(of_gene["expression"].min() or 0), 0.0)  # ty: ignore
        for column, branch in enumerate(branches):
            ax = axes[row * across + column]
            of = of_branch[branch]
            ax.scatter(
                of["pseudotime"], of[gene], s=1.6, color=shades[branch], alpha=0.35,
                linewidths=0, rasterized=True,
            )  # fmt: skip
            if of.height:
                _subtitle(
                    ax, f"{_percent(float((of[gene] > 0).to_numpy().mean()))} of cells"
                )
            line = of_gene.filter(branch=branch).sort("pseudotime")
            for colour, thick in (("white", 2.6), (INK, 1.2)):
                ax.plot(
                    line["pseudotime"],
                    line["expression"],
                    color=colour,
                    linewidth=thick,
                )
            ax.set_xlim(-0.03 * end, 1.05 * end)
            ax.set_ylim(low - 0.06 * (high - low), high + 0.08 * (high - low))
            ax.xaxis.set_major_locator(MaxNLocator(2, steps=[1, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
            ax.spines[["top", "right"]].set_visible(False)
            ax.minorticks_off()
            if not row:
                ax.set_title(branch, loc="left", fontweight="bold", pad=12)
            if not column:
                ax.set_ylabel(titles[gene], fontstyle="italic")
    axes[0].figure.supxlabel("Pseudotime from the start cell", fontsize=7)
    return axes


@atomic
@beartype
def program_plot(
    weights: pl.DataFrame,
    *,
    n_genes: int = 10,
    titles: Mapping[str, str] | None = None,
    feature_labels: Mapping[str, str] | None = None,
    silhouette: Mapping[str, float] | None = None,
) -> np.ndarray:
    """The top genes of every programme, ranked by their weight.

    A gene among the top genes of more than one programme is in grey with an open
    dot, with a key, so that what tells a programme apart stands out; where every
    gene is, none is marked. A gene id such as `CCL5_ENSG00000161570` is shown as
    `CCL5`, unless two ids share that symbol. Weights that are not finite are left
    out.

    Args:
        weights: `bixverse.nmf.get_w` output: `gene_id` and one column per
            programme.
        n_genes: Genes per programme.
        titles: Programme column to panel title.
        feature_labels: Gene id to the name shown.
        silhouette: Programme column to the mean silhouette of its consensus
            cluster, shown under the title. 1 where the runs agree.

    Returns:
        The plot.

    Raises:
        ValueError: If there is no `gene_id` or no programme column,
            `n_genes` is below 1, or `silhouette` misses a programme.

    Examples:
        >>> res = bv.nmf.consensus_nmf(sc, k=8)
        >>> program_plot(bv.nmf.get_w(res))
    """
    programmes = [c for c, d in weights.schema.items() if d.is_numeric()]
    if "gene_id" not in weights.columns or not programmes:
        raise ValueError("`weights` needs `gene_id` and one column per programme")
    if n_genes < 1:
        raise ValueError("`n_genes` must be at least 1")
    if silhouette is not None and not set(programmes) <= set(silhouette):
        lost = [p for p in programmes if p not in silhouette]
        raise ValueError(f"No silhouette for: {lost}")
    shown = _symbols(weights["gene_id"].to_list(), feature_labels)

    tops = [
        weights.filter(pl.col(p).is_finite()).sort(p, descending=True).head(n_genes)
        for p in programmes
    ]
    genes = max((len(shown[g]) for top in tops for g in top["gene_id"]), default=0)
    heads = max(len(_title(p, titles)) for p in programmes)
    # inches a panel: wider for long names, and then fewer to a row of the page
    width = max(1.75, 0.055 * genes + 0.9, 0.06 * heads)
    # three or four to a row, whichever leaves the smaller gap at the end
    columns = max((4, 3), key=lambda c: (len(programmes) % c or c) / c)
    columns = min(columns, max(1, int(7.2 // width)))
    listed = Counter(g for top in tops for g in top["gene_id"])
    # the key has a row of its own, two where one panel is all the width there is
    shares = len({n > 1 for n in listed.values()}) == 2  # nothing leads if all are
    across = 1 if columns == 1 or len(programmes) == 1 else 2
    key = 0.2 * (3 - across) if shares else 0
    rows_of = -(-len(programmes) // columns)
    # 0.15 for the shared x title, which few genes in one row leave no room for
    height = 0.5 + 0.13 * n_genes + (0.15 + key) / rows_of
    if silhouette is not None:
        height += 0.1  # for the line under each title
    axes = _facets(len(programmes), width, height, columns)
    for ax, programme, top in zip(axes, programmes, tops, strict=False):
        values = top[programme].to_numpy()
        rows = np.arange(top.height)
        shared = np.array(
            [shares and listed[g] > 1 for g in top["gene_id"]], dtype=bool
        )
        # inks, not the palette: a palette colour would read as a cell type
        ax.hlines(rows, 0, values, color=HAIR, linewidth=0.8)
        for those, colour, fill in ((~shared, INK, INK), (shared, GREY, "white")):
            if those.any():
                ax.plot(
                    values[those],
                    rows[those],
                    "o",
                    color=colour,
                    markerfacecolor=fill,
                    markersize=3.5,
                    clip_on=False,
                )
        ax.set_yticks(rows, [shown[g] for g in top["gene_id"]], fontstyle="italic")
        for label, faded in zip(ax.get_yticklabels(), shared, strict=True):
            label.set_color(GREY if faded else INK)
        ax.set_ylim(top.height - 0.4, -0.6)  # the first on top
        ax.set_xlim(0, float(values.max(initial=0)) * 1.1 or 1)
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        if silhouette is None:
            ax.set_title(_title(programme, titles))
        else:
            ax.set_title(_title(programme, titles), pad=12)
            ax.annotate(
                f"silhouette {silhouette[programme]:.2f}", (0.5, 1), (0, 2),
                xycoords="axes fraction", textcoords="offset points",
                ha="center", va="bottom", fontsize=6, color=GREY,
            )  # fmt: skip
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.minorticks_off()
    figure = axes[0].figure
    figure.supxlabel("Gene weight", fontsize=7)
    if shares:
        keys = [
            (INK, INK, f"In this top {n_genes} only"),
            (GREY, "white", f"Also in another top {n_genes}"),
        ]
        figure.legend(
            handles=[
                Line2D([], [], marker="o", ls="", ms=3.5, color=c, mfc=f, label=t)
                for c, f, t in keys
            ],
            loc="outside upper center",
            ncols=across,
            frameon=False,
        )
    return axes
