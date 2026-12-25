"""How many cells of each type there are, by sample, and where that changes."""

import textwrap
from collections.abc import Mapping

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.mlab import GaussianKDE

from bixverse_plots.labels import _boxed_labels, _corner_axes
from bixverse_plots.look import (
    DIVERGING,
    DOWN,
    GREY,
    INK,
    PALE,
    UP,
    Cells,
    Lineages,
    _arrange,
    _bar,
    _hairlines,
    _levels,
    _limit,
    _note,
    _numbers,
    _obs,
    _open,
    _rail,
    _sides,
    _spread,
    _subtitle,
    _titled,
    _width,
)
from bixverse_plots.maps import (
    Experiment,
    _cloud,
    _hold,
    _limits,
    _shape,
    _xy,
)
from bixverse_plots.panels import _new_axes, atomic


def _rows_axes(
    ax: Axes | None,
    blocks: list[list[str]],
    shades: Mapping[str, str],
    width: float,
) -> tuple[Axes, dict[str, float]]:
    """Axes with a row per cell type, the first on top."""
    rows = _spread(blocks)
    last = max(rows.values())
    if ax is None:
        longer = max(0, max(map(len, rows)) - 18)  # long names get their own room
        ax = _new_axes(min(width + 0.055 * longer, 7.2), 0.7 + 0.24 * (last + 1))
    ax.set_ylim(last + 0.6, -0.6)
    _open(ax, left=False)
    _rail(ax, rows, shades)
    _hairlines(ax, blocks, rows)
    return ax, rows


def _milo_rows(
    milo: bv.de.MiloR,
    lineages: Lineages | None,
    colours: Mapping[str, str] | None,
    alpha: float,
    ax: Axes | None,
) -> tuple[Axes, dict[str, float], pl.DataFrame, dict[str, tuple[np.ndarray, ...]]]:
    """The rows of the Milo plots by cell type.

    Returns the axes, the height of every row, the neighbourhoods that count and,
    per cell type, their fold changes and which of them are significant.
    """
    info, kind = milo.nhoods_info, "majority_celltype"
    if info is None or kind not in info.columns:
        raise ValueError("Run `bixverse.de.add_nhoods_info` first")
    info = info.drop_nulls(kind).filter(
        pl.col("logFC").is_finite(), pl.col("SpatialFDR").is_finite()
    )
    if not info.height:
        raise ValueError("No neighbourhood has a finite fold change and spatial FDR")
    blocks, shades = _arrange(_levels(info[kind]), lineages, colours)
    ax, rows = _rows_axes(ax, blocks, shades, 4.2)
    cells = {}
    for name in rows:
        here = info.filter(pl.col(kind).cast(pl.String) == name)
        cells[name] = (here["logFC"].to_numpy(), here["SpatialFDR"].to_numpy() <= alpha)
    return ax, rows, info, cells


def _milo_frame(
    ax: Axes,
    rows: Mapping[str, float],
    cells: Mapping[str, tuple[np.ndarray, ...]],
    reach: float,
    note: str,
    groups: tuple[str, str] | None,
) -> Axes:
    """Zero line, x axis and the Tested, Down and Up columns of the same plots."""
    ax.axvline(0, color=INK, linewidth=0.5, linestyle=(0, (3, 2)), zorder=0)
    ax.set_xlim(-reach, reach)
    ax.set_xlabel(r"log$_2$ fold change")
    table = {
        "Tested": {name: len(change) for name, (change, _) in cells.items()},
        "Down": {n: int((hit & (c < 0)).sum()) for n, (c, hit) in cells.items()},
        "Up": {n: int((hit & (c > 0)).sum()) for n, (c, hit) in cells.items()},
    }
    _numbers(ax, rows, table)
    for head in ax.texts:
        head.set_color({"Down": DOWN, "Up": UP}.get(head.get_text(), head.get_color()))
    _note(ax, note)
    if groups:
        _sides(ax, groups)
    return ax


@atomic
@beartype
def milo_violin_plot(
    milo: bv.de.MiloR,
    *,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    alpha: float = 0.1,
    limit: float | int | None = None,
    groups: tuple[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """The fold change of every Milo neighbourhood, by cell type.

    A dot is a neighbourhood, coloured when it is significant, the grey shape
    all of them and the black tick their median. The columns count them.
    Neighbourhoods without a finite fold change and spatial FDR are left out.

    Args:
        milo: `bixverse.de.add_nhoods_info` result.
        lineages: Lineage name to its cell types, which sets the row order and
            the colours.
        colours: Colour per cell type.
        alpha: Significant neighbourhoods have a spatial FDR of at most this.
        limit: Fold change where the colours stop. Defaults to the 95th
            percentile of the significant ones, as in `milo_nhood_plot`.
        groups: The two groups compared, to say under the x axis which has
            more cells on each side, for instance `("ctrl", "stim")`. The
            first is the group higher where the fold change is negative.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If the neighbourhoods have no cell type yet, none has a
            finite fold change, or `lineages` or `colours` misses a cell type.

    Examples:
        >>> milo = bv.de.add_nhoods_info(
        ...     milo, cell_info=sc.obs(filtered=True)["cell_type"]
        ... )
        >>> milo_violin_plot(milo)
    """
    ax, rows, info, cells = _milo_rows(milo, lineages, colours, alpha, ax)
    significant = info.filter(pl.col("SpatialFDR") <= alpha)
    limit = _limit(significant["logFC"]) if limit is None else limit
    reach = 1.08 * float(np.abs(info["logFC"].to_numpy()).max())
    grid = np.linspace(-reach, reach, 300)
    rng = np.random.default_rng(0)
    for name, y in rows.items():
        change, hit = cells[name]
        width = np.full(len(change), 0.1)
        if len(change) > 5 and np.ptp(change) > 0:
            density = GaussianKDE(change)
            shape = density(grid)
            # read off the grid: evaluating at every dot grows with their square
            width = 0.36 * np.interp(change, grid, shape) / shape.max()
            shape = 0.42 * shape / shape.max()
            ax.fill_between(
                grid, y - shape, y + shape, where=shape > 0.004, color="#e6e9eb",
                linewidth=0, zorder=1,
            )  # fmt: skip
        height = y + rng.uniform(-1, 1, len(change)) * width
        ax.scatter(
            change[~hit], height[~hit], s=2, c="#c0c7cb", linewidths=0, zorder=2,
            rasterized=True,
        )  # fmt: skip
        ax.scatter(
            change[hit], height[hit], s=4, c=change[hit], cmap=DIVERGING,
            vmin=-limit, vmax=limit, linewidths=0, zorder=3, rasterized=True,
        )  # fmt: skip
        ax.plot(
            [np.median(change)] * 2,
            [y - 0.3, y + 0.3],
            color=INK,
            linewidth=1.1,
            zorder=4,
        )
    note = f"Coloured: spatial FDR ≤ {alpha:g}"
    return _milo_frame(ax, rows, cells, reach, note, groups)


@atomic
@beartype
def milo_forest_plot(
    milo: bv.de.MiloR,
    *,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    alpha: float = 0.1,
    groups: tuple[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """The median fold change of the Milo neighbourhoods of every cell type.

    One dot per cell type, without its spread: `milo_violin_plot` shows every
    neighbourhood, and its columns are the same here. Neighbourhoods without a
    finite fold change and spatial FDR are left out.

    Args:
        milo: `bixverse.de.add_nhoods_info` result.
        lineages: Lineage name to its cell types, which sets the row order and
            the colours.
        colours: Colour per cell type.
        alpha: The Down and Up columns count the neighbourhoods with a spatial
            FDR of at most this.
        groups: The two groups compared, to say under the x axis which has
            more cells on each side, for instance `("ctrl", "stim")`. The
            first is the group higher where the fold change is negative.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If the neighbourhoods have no cell type yet, none has a
            finite fold change, or `lineages` or `colours` misses a cell type.

    Examples:
        >>> milo = bv.de.add_nhoods_info(
        ...     milo, cell_info=sc.obs(filtered=True)["cell_type"]
        ... )
        >>> milo_forest_plot(milo)
    """
    ax, rows, _, cells = _milo_rows(milo, lineages, colours, alpha, ax)
    far = 0.0
    for name, y in rows.items():
        middle = float(np.median(cells[name][0]))
        ax.scatter([middle], [y], s=22, c=INK, linewidths=0, zorder=3)
        far = max(far, abs(middle))
    note = f"Median of neighbourhoods\nDown, Up: spatial FDR ≤ {alpha:g}"
    # at least two-fold each way, so that a small median does not look large
    return _milo_frame(ax, rows, cells, max(1.0, 1.15 * far), note, groups)


@atomic
@beartype
def composition_plot(
    x: Cells,
    groupby: str,
    sample_key: str,
    *,
    group_key: str | None = None,
    donor_key: str | None = None,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """The share of every cell type in every sample.

    One bar per sample, 100 % high, with the number of cells above it. With
    `group_key` the samples are grouped; with `donor_key` as well, the bars of a donor
    stand side by side. Numbers in names are in order, 2 before 10, and the figure
    is never wider than a page. This describes the composition; test it with
    `bixverse.de.test_proportions` or Milo.

    Args:
        x: The object, or its `obs` table.
        groupby: obs column with the cell type.
        sample_key: obs column with the sample.
        group_key: obs column with one value per sample. Enum levels set the
            order of the groups.
        donor_key: obs column with the donor, for one sample per donor and condition.
        lineages: Lineage name to its cell types, which sets the order of the
            stack and the colours.
        colours: Colour per cell type.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column is missing or empty, a sample is in more than
            one condition, `donor_key` comes without `group_key` or a donor has two
            samples in one, or `lineages` or `colours` misses a cell type.

    Examples:
        >>> composition_plot(
        ...     sc, groupby="cell_type", sample_key="donor", group_key="condition"
        ... )
    """
    if donor_key and not group_key:
        raise ValueError("`donor_key` needs `group_key`")
    by = list(dict.fromkeys(c for c in (donor_key, group_key, sample_key) if c))
    obs = _obs(x, [groupby, *by])
    if not obs.height:
        raise ValueError(f"No cells with a value in all of: {[groupby, *by]}")
    obs = obs.with_columns(
        obs[c].cast(pl.String).cast(pl.Enum(_levels(obs[c]))) for c in by
    )
    blocks, shades = _arrange(_levels(obs[groupby]), lineages, colours)
    types, fill = list(shades), list(shades.values())
    bars = obs.select(by).unique().sort(by)
    if bars[sample_key].n_unique() != bars.height:
        raise ValueError(f"A sample is in more than one `{group_key}`")
    if (
        donor_key
        and group_key
        and bars.select(donor_key, group_key).is_duplicated().any()
    ):
        raise ValueError(
            f"A `{donor_key}` has two samples in one `{group_key}`: "
            f"pass one sample per `{donor_key}` and `{group_key}`, "
            "or leave `donor_key` out"
        )
    counted = obs.group_by(sample_key, groupby).len()
    wide = bars.join(
        counted.pivot(groupby, index=sample_key, values="len"),
        on=sample_key,
        how="left",
        maintain_order="left",
    )
    counts = wide.select(types).fill_null(0).to_numpy().astype(float)
    total = counts.sum(axis=1)
    share = 100 * counts / total[:, None]

    at = np.arange(bars.height, dtype=float)
    width, ticks, names = 0.85, at, bars[sample_key].cast(pl.String).to_list()
    groups, notes = [], [f"{n:,.0f}" for n in total]
    states: list[str] = []
    if donor_key and group_key:
        names, slots = _levels(bars[donor_key]), _levels(bars[group_key])
        states = bars[group_key].cast(pl.String).to_list()
        ticks, step = np.arange(len(names), dtype=float), 0.84 / len(slots)
        at = np.array(
            [
                names.index(donor) + (slots.index(state) - (len(slots) - 1) / 2) * step
                for donor, state in zip(
                    bars[donor_key].cast(pl.String), states, strict=True
                )
            ]
        )
        width = 0.9 * step
        notes = [f"{s}\n{n}" for s, n in zip(states, notes, strict=True)]
    elif group_key:
        states = bars[group_key].cast(pl.String).to_list()
        at += 0.8 * np.cumsum(
            [i > 0 and s != states[i - 1] for i, s in enumerate(states)]
        )
        groups = list(dict.fromkeys(states))
    # a page is 7.2 inches: past that the bars get thinner
    # shortcut: past about 60 samples the counts touch; split the figure then
    inches = min(0.32 * bars.height if donor_key else 0.24 * (at[-1] + 1), 5.6)
    longest = max(map(len, names))
    widest = max(len(part) for n in notes for part in n.split("\n"))

    def fit(room: float) -> tuple[bool, bool]:
        """Whether the counts and the names under the bars must stand up."""
        each = room / len(names)
        if not donor_key:
            return True, 0.05 * longest > room / (at[-1] + 1)
        return 0.042 * widest > each * 0.84 / len(slots), 0.05 * longest > each

    upright, turned = fit(inches)
    if ax is None:
        longer = max(longest - 8, 0) if turned else 0
        if donor_key and upright:
            longer += max(max(map(len, states)) - 4, 0)
        # beside the bars: the y axis and the legend, two columns from 19 types on
        beside = 0.6 + (0.25 + _width(types)) * (1 + (len(types) > 18))
        beside = max(beside, 1.6)
        ax = _new_axes(min(inches + beside, 7.2), 2.6 + 0.045 * longer)
        # `.size` may give less than asked for
        given = ax.figure  # the whole figure, or a part of a panel
        upright, turned = fit(min(inches, given.bbox.width / given.dpi - beside))
    height = ax.figure.bbox.height / ax.figure.dpi
    if donor_key and upright:
        notes = [n.replace("\n", " ") for n in notes]
    floor = np.zeros(bars.height)
    for j, (name, colour) in enumerate(zip(types, fill, strict=True)):
        ax.bar(
            at,
            share[:, j],
            width,
            floor,
            color=colour,
            edgecolor="white",
            linewidth=0.4,
            label=name,
        )
        floor += share[:, j]
    for place, note in zip(at, notes, strict=True):
        ax.text(
            place,
            101,
            note,
            ha="center",
            va="bottom",
            fontsize=5,
            color=GREY,
            rotation=90 if upright else 0,
        )
    ax.annotate(
        "Cells",  # heads the row of numbers
        (0, 101),
        xycoords=("axes fraction", "data"),
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=5.5,
        fontweight="bold",
        color=GREY,
        annotation_clip=False,
    )
    # over the counts, which take this share of the axes, more in a low figure
    part = 0.035 * widest / (0.65 * height)
    line = max(118, (102 + 12 * part) / (1 - part))
    for state in groups:
        here = at[[s == state for s in states]]
        ax.plot(
            [here[0] - 0.4, here[-1] + 0.4],
            [line, line],
            color="black",
            lw=0.6,
            clip_on=False,
        )
        # wrapped to the width of the group
        room = (here[-1] - here[0] + 1) * inches / (at[-1] + 1)
        title = textwrap.fill(state, max(int(room / 0.05), 8), break_long_words=False)
        ax.text(here.mean(), line + 2, title, ha="center", va="bottom", fontsize=6)
    ax.set_xticks(ticks, names, rotation=90 if turned else 0)
    # the same small margin with and without `donor_key`: the legend follows the bars
    edge = width / 2 + 0.175
    ax.set_xlim(at[0] - edge, at[-1] + edge)
    ax.set_ylim(0, line + 12 if groups else 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_ylabel("% of cells")
    ax.minorticks_off()
    ax.tick_params(axis="x", length=0)
    if donor_key:
        ax.set_xlabel(_titled(donor_key))
    handles, entries = ax.get_legend_handles_labels()
    handles, entries = handles[::-1], entries[::-1]  # top of the stack first
    columns = int(np.ceil(len(types) * 10.5 / (height * 72)))
    if columns == 1:  # a gap between lineages, as the rows of the other plots have
        for end in np.cumsum([len(b) for b in blocks[::-1]])[-2::-1]:
            handles.insert(end, Line2D([], [], linestyle="none"))
            entries.insert(end, "")
    ax.legend(
        handles,
        entries,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=5.5,
        handlelength=1,
        ncols=columns,
    )
    return ax


def _sizes(ax: Axes, cells: np.ndarray) -> None:
    """A key to the dot sizes: round numbers near a small, the median and the top."""
    largest = cells.max()
    steps = [m * 10**k for k in range(8) for m in (1, 2, 5)]
    round_ = np.array([n for n in steps if n <= largest])  # never above the data
    values = [
        int(round_[np.abs(np.log(round_ / n)).argmin()])
        for n in np.quantile(cells, [0.05, 0.5, 1])
    ]
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            color=GREY,
            markeredgewidth=0,
            markersize=np.sqrt(1 + 17 * n / largest),
            label=f"{n:,}",
        )
        for n in dict.fromkeys(values)
    ]
    ax.legend(
        handles=handles,
        title="Cells",
        loc="upper left",
        bbox_to_anchor=(1.0, 0.34),
        frameon=False,
        fontsize=5.5,
        alignment="left",
    )


def _ends(bar: Axes, words: list[str]) -> None:
    """Under and over the colour bar, what its blue and its red end stand for."""
    bar.set_title(bar.get_title(loc="left"), fontsize=6, loc="left", pad=17)
    sides = zip((0, 1), (-8, 8), ("top", "bottom"), (DOWN, UP), words, strict=True)
    for y, away, va, colour, text in sides:
        bar.annotate(
            text,
            (0, y),
            xytext=(0, away),
            xycoords="axes fraction",
            textcoords="offset points",
            va=va,
            fontsize=6,
            color=colour,
            annotation_clip=False,
        )


@atomic
@beartype
def milo_nhood_plot(
    sc: Experiment,
    milo_res: bv.de.MiloR,
    *,
    embedding: str = "umap",
    alpha: float = 0.1,
    labels: bool = False,
    limit: float | int | None = None,
    groups: tuple[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Where on the embedding abundance changes, neighbourhood by neighbourhood.

    Significant neighbourhoods are coloured by fold change, blue down and red
    up, and their area grows with their number of cells, as the key shows. The
    others are grey.

    Args:
        sc: The object Milo ran on.
        milo_res: `bixverse.de.test_nhoods` result.
        embedding: Name of the embedding.
        alpha: Significant neighbourhoods have a spatial FDR of at most this.
        labels: Also name the cell types, after `bixverse.de.add_nhoods_info`.
        limit: Fold change where the colours stop. Defaults to the 95th
            percentile of the significant ones.
        groups: The two groups compared, to say at the ends of the colour bar
            which has more cells, for instance `("ctrl", "stim")`. The first
            is the group higher where the fold change is negative.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If `labels` is set without `bixverse.de.add_nhoods_info`.

    Examples:
        >>> milo_nhood_plot(sc, milo_res=milo)
    """
    nodes = bv.pl.extract_milo_plot_data(sc, milo_res, embedding=embedding, alpha=alpha)
    table = nodes.nodes
    kind = "majority_celltype"
    if labels and kind not in table.columns:
        raise ValueError("`labels` needs `bixverse.de.add_nhoods_info` first")
    cells = bv.pl.extract_embedding_data(sc, embedding)
    # framed as `embedding_plot`, so the two line up in a panel
    limits = _limits(_xy(cells), 2.9, 0.11 if labels else 0.03)
    words = [f"Higher in {g}" for g in groups or ()]
    if ax is None:
        beside = max(0.65, _width(words) + 0.2) if words else 0.65
        ax = _new_axes(2.9 * _shape(limits) + beside, 3.2)
    _hold(ax, limits)
    _cloud(ax, cells, PALE)
    # the strongest on top
    # a fold change that is not a number has no colour
    coloured = (pl.col("is_sig") & pl.col("logFC").is_finite()).fill_null(False)
    hit = table.filter(coloured).sort(pl.col("logFC").abs())
    rest = table.filter(~coloured)
    ax.scatter(
        rest["dim_1"], rest["dim_2"], s=2, c="#c0c7cb", linewidths=0, rasterized=True
    )
    if limit is None:
        limit = _limit(hit["logFC"])
    largest = float(table["size"].to_numpy().max())
    size = 1 + 17 * hit["size"].to_numpy() / largest
    points = ax.scatter(
        hit["dim_1"], hit["dim_2"], s=size, c=hit["logFC"], cmap=DIVERGING,
        vmin=-limit, vmax=limit, edgecolors="white", linewidths=0.15, rasterized=True,
    )  # fmt: skip
    # a neighbourhood of mostly unlabelled cells has no name
    if labels and table[kind].drop_nulls().len():
        spots = table.drop_nulls(kind).group_by(kind)
        spots = spots.agg(pl.col("dim_1", "dim_2").median()).sort(kind)
        _boxed_labels(
            ax,
            spots["dim_1"].to_numpy(),
            spots["dim_2"].to_numpy(),
            spots[kind].to_list(),
            [INK] * spots.height,
            6,
            avoid_x=cells["dim_1"].to_numpy(),
            avoid_y=cells["dim_2"].to_numpy(),
        )
    _corner_axes(ax, embedding.upper(), 6)
    bar = _bar(ax, points, r"log$_2$ FC", (1.02, 0.42, 0.025, 0.38), extend="both")
    if words:
        _ends(bar, words)
    _sizes(ax, table["size"].to_numpy())
    text = f"{hit.height:,} of {table.height:,} neighbourhoods"
    return _subtitle(ax, f"{text} at spatial FDR ≤ {alpha:g}")
