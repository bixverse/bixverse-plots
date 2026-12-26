"""Palantir: the branches on the map, the fate of cells and genes along a branch.

The numbers come from `bixverse.traj.run_palantir` and `run_gene_trends`.
"""

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import KDTree

from bixverse_plots.heatmap import _finish, _key, _marsilea
from bixverse_plots.labels import _boxed_labels
from bixverse_plots.look import (
    DIVERGING,
    GREY,
    INK,
    Lineages,
    Scale,
    _bar,
    _listed,
    _plottable,
    _subtitle,
    _width,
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
from bixverse_plots.trends import _branches, _symbols

if TYPE_CHECKING:
    import marsilea


def _joined(
    fate: bv.traj.PalantirRes,
    x: bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells,
    embedding: str,
) -> pl.DataFrame:
    """The place, pseudotime, entropy and fates of every cell of the result."""
    cells = (
        bv.pl.extract_embedding_data(x, embedding)
        .join(fate.pseudotime, on="cell_id")
        .join(fate.branch_probs, on="cell_id")
    )
    if not cells.height:
        raise ValueError("No cell of `x` is in the Palantir result")
    return cells


_STEPS = 60  # points on a branch


def _smooth(line: np.ndarray, width: float) -> np.ndarray:
    """The line at even steps, each point averaged with those around it."""
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    even = np.linspace(0, along[-1], _STEPS)
    line = np.stack([np.interp(even, along, c) for c in line.T], axis=1)
    # mirrored at both ends, so that they stay where they are
    head, tail = 2 * line[0] - line[15:0:-1], 2 * line[-1] - line[-2:-17:-1]
    apart = np.arange(_STEPS)[:, None] - np.arange(-15, _STEPS + 15)
    weight = np.exp(-0.5 * (apart / width) ** 2)
    out = weight @ np.concatenate([head, line, tail])
    return out / weight.sum(axis=1, keepdims=True)


def _path(xy: np.ndarray, share: np.ndarray, first: int, last: int) -> np.ndarray:
    """A line from the first cell to the last through the cells of a branch.

    The shortest way over neighbouring cells, where a long step or an unlikely cell
    costs more, so it stays on the cells. Then it is moved to their middle.
    """
    count = len(xy)
    away, near = KDTree(xy).query(xy, k=min(16, count))
    start, end = np.repeat(np.arange(count), near.shape[1] - 1), near[:, 1:].ravel()
    likely = share / (share.max() or 1) + 1e-3
    cost = away[:, 1:].ravel() ** 2 / np.sqrt(likely[start] * likely[end]) + 1e-12
    # an island is reached over the narrowest gap
    _, island = connected_components(coo_array((cost, (start, end)), (count,) * 2))
    while (outside := island != island[first]).any():
        inside, beyond = np.flatnonzero(~outside), np.flatnonzero(outside)
        gap, which = KDTree(xy[inside]).query(xy[beyond])
        b = beyond[gap.argmin()]
        start, end = np.r_[start, inside[which[gap.argmin()]]], np.r_[end, b]
        cost = np.r_[cost, gap.min() ** 2 + 1e-12]
        island[island == island[b]] = island[first]
    graph = coo_array((cost, (start, end)), (count,) * 2).tocsr()
    _, before = dijkstra(graph, False, first, return_predecessors=True)
    way = [last]
    while way[-1] != first:
        way.append(before[way[-1]])
    line = _smooth(xy[way[::-1]], 0.1)
    reach = 0.12 * np.ptp(xy, axis=0).max()
    step = np.arange(_STEPS)
    around = np.exp(-0.5 * ((step[:, None] - step) / 6) ** 2)
    for _ in range(3):
        off, at = KDTree(line).query(xy)
        weight = share * (off < reach)
        total = np.bincount(at, weight, _STEPS)
        sums = np.stack([np.bincount(at, weight * c, _STEPS) for c in xy.T], axis=1)
        hold = 0.02 * total.max() + 1e-12  # where there are no cells
        line = (around @ sums + hold * line) / ((around @ total)[:, None] + hold)
        line[0], line[-1] = xy[first], xy[last]
        line = _smooth(line, 4)
    line[0], line[-1] = xy[first], xy[last]
    return line


def _trunk(line: np.ndarray, every: list[np.ndarray], near: float) -> int:
    """Lay a branch on the others while it runs with them; where it leaves the last."""
    places = [KDTree(v).query(line) for v in every]
    away = np.stack([d for d, _ in places])
    alone = (away < near).sum(axis=0) == 1  # near itself only
    last = len(line) - 2  # an arrow needs two points
    split = min(int(np.argmax(alone)), last) if alone.any() else last
    # the closer they are, the more they become one
    pull = np.clip(1 - (away / near) ** 2, 0, None)
    beside = np.stack([v[at] for v, (_, at) in zip(every, places, strict=True)])
    middle = (pull[..., None] * beside).sum(axis=0) / pull.sum(axis=0)[:, None]
    line[1 : split + 1] = middle[1 : split + 1]
    return split


def _end_at(bar: Axes, top: float) -> None:
    """A last tick at the end of the colours, where every branch is as likely."""
    ticks = [t for t in bar.get_yticks() if 0 <= t <= 0.88 * top]  # clear of the top
    text = bar.yaxis.get_major_formatter().format_ticks(ticks)
    bar.set_yticks([*ticks, top], [*text, f"{top:.2f}"])
    bar.get_yticklabels()[-1].set_verticalalignment("top")  # clear of the title


@atomic
@beartype
def trajectory_plot(
    x: bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells,
    fate: bv.traj.PalantirRes,
    embedding: str = "umap",
    colour_by: Literal["pseudotime", "entropy"] = "pseudotime",
    *,
    cells: Mapping[str, str] | None = None,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    cmap: Scale = "viridis",
    labels: bool = False,
) -> Axes:
    """The branches of a Palantir run as arrows over the map.

    Every arrow goes from the start cell, the ring, to the end cell of its branch,
    over the cells that are likely to end there. It is dark while branches run
    together. It is a guide for the eye that Palantir does not compute: read the
    order of the cells from their colour.

    Args:
        x: The object that Palantir was run on.
        fate: The result of `bixverse.traj.run_palantir`.
        embedding: Name of the embedding.
        colour_by: Colour the cells by `"pseudotime"`, or by `"entropy"`, which is
            high where a cell can still end in several branches. Its colours end
            where all branches are equally likely.
        cells: Name to cell id, to mark some cells.
        lineages: Lineage name to its branches, which sets the order and the
            colours.
        colours: Colour per branch.
        cmap: Colour scale of the cells.
        labels: Name the branches on the map too, at the ends of their arrows.

    Returns:
        The plot.

    Raises:
        ValueError: If `x` shares no cell with the result, a cell of `cells` is
            not in it, or `lineages` or `colours` misses a branch.

    Examples:
        >>> fate = bv.traj.run_palantir(sc, early_cell="cell_0001")
        >>> trajectory_plot(sc, fate=fate)
    """
    frame = _joined(fate, x, embedding)
    blocks, shades = _branches(fate.branches, lineages, colours)
    branches = [b for block in blocks for b in block]
    xy, row = _xy(frame), {c: i for i, c in enumerate(frame["cell_id"])}
    if lost := [c for c in (cells or {}).values() if c not in row]:
        raise ValueError(f"Not in `x` or the Palantir result: {lost}")
    limits = _limits(xy, 2.9, 0.07 if labels else 0.03)  # room for the boxes
    columns = -(-len(branches) // 11)  # the colour bar stands above them
    beside = max(1.0, columns * _legend_inches(branches))
    ax = _new_axes(2.9 * _shape(limits) + beside, 3.2)
    _hold(ax, limits)
    # the entropy where all branches are equally likely; 0 with a single branch
    most = float(np.log(len(branches))) if colour_by == "entropy" else 0.0
    scale: dict[str, Any] = {"vmin": 0.0, "vmax": most} if most else {}
    points = _cloud(ax, frame, frame[colour_by].to_numpy(), cmap=cmap, **scale)
    bar = _bar(ax, points, colour_by.capitalize(), (1.02, 0.55, 0.025, 0.35))
    if most:
        _end_at(bar, most)
    first = row.get(fate.start_cell)
    lines = {
        b: _path(xy, frame[b].to_numpy(), first, row[fate.terminal_states[b]])
        for b in branches
        # a subset can lack one of these cells
        if first is not None and fate.terminal_states[b] in row
    }
    near = 0.02 * (limits[3] - limits[2])
    every = [line.copy() for line in lines.values()]
    for branch, line in lines.items():
        split = _trunk(line, every, near)
        ax.plot(*line[:-2].T, color="white", linewidth=3.2, zorder=3)
        ax.plot(*line[: split + 1].T, color=INK, linewidth=1.4, zorder=4)
        ax.add_patch(
            FancyArrowPatch(
                path=Path(line[split:]),
                arrowstyle="-|>,head_length=4,head_width=2",
                color=shades[branch],
                linewidth=1.4,
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
        )  # fmt: skip
    if labels and lines:
        tips = np.array([line[-1] for line in lines.values()])
        _boxed_labels(
            ax, *tips.T, list(lines), [shades[b] for b in lines], 6,
            avoid_x=xy[:, 0], avoid_y=xy[:, 1],
        )  # fmt: skip
    if first is not None:
        ax.scatter(
            *xy[first], s=26, color="white", edgecolors=INK, linewidths=1, zorder=6
        )
    for name, cell in (cells or {}).items():
        shape = "circle" if len(name) <= 5 else "round"  # a long name, a huge circle
        ax.annotate(
            name, tuple(xy[row[cell]]), ha="center", va="center", fontsize=5.5,
            fontweight="bold", color=INK, zorder=7,
            bbox={"boxstyle": f"{shape},pad=0.25", "fc": "white", "ec": INK, "lw": 0.6},
        )  # fmt: skip
    # a subset can lack the start or an end: the key names only what is drawn
    handles = [Line2D([], [], color=shades[b], lw=1.6, label=b) for b in lines]
    if first is not None:
        ring = Line2D(
            [], [], marker="o", ls="", ms=4.5, mfc="white", mec=INK, label="Start"
        )
        handles.insert(0, ring)
    if handles:
        ax.legend(
            handles=handles, loc="lower left", bbox_to_anchor=(1.0, 0.0),
            title="Branch", alignment="left", ncols=columns,
        )  # fmt: skip
    _corner_axes(ax, embedding.upper(), 6)
    return _subtitle(ax, f"{frame.height:,} cells")


@atomic
@beartype
def gene_trend_heatmap_plot(
    trends: "bv.traj.GeneTrendsRes | pl.DataFrame",
    genes: str | Sequence[str] | None = None,
    *,
    n_genes: int = 10,
    lineages: Lineages | None = None,
    colours: Mapping[str, str] | None = None,
    feature_labels: Mapping[str, str] | None = None,
    show_level: bool = False,
) -> "marsilea.Heatmap":
    """Fitted expression along pseudotime, one row per gene and one block per branch.

    The genes stand under the place where they are highest: the start, or the end
    of one branch. There they are ordered by when they turn off or on.
    Every gene is scaled to its own mean and standard deviation over all branches,
    and colours stop at three of them.

    Args:
        trends: The result of `bixverse.traj.run_gene_trends`, or its `trends`.
        genes: The genes to draw. Defaults to the `n_genes` of the start and of
            each branch that stand out most from the other ends.
        n_genes: Genes per block of rows.
        lineages: Lineage name to its branches, which sets the order and the
            colours.
        colours: Colour per branch.
        feature_labels: Gene id to the name shown.
        show_level: Write the highest fitted expression of each gene over all branches
            beside its name, which the scaling hides.

    Returns:
        The plot. Its `.ax` is the Marsilea board.

    Raises:
        ValueError: If a column or gene is missing, `genes` is empty, `n_genes`
            is below 1, a gene has no fit in a branch, or `lineages` or `colours`
            misses a branch.

    Examples:
        >>> trends = bv.traj.run_gene_trends(sc, palantir_res=fate, features=genes)
        >>> gene_trend_heatmap_plot(trends)
    """
    if n_genes < 1:
        raise ValueError("`n_genes` must be at least 1")
    frame = trends if isinstance(trends, pl.DataFrame) else trends.trends
    columns = ("branch", "gene", "pseudotime", "expression")
    frame = _plottable(frame, columns, columns[2:]).with_columns(
        pl.col("branch", "gene").cast(pl.String)
    )
    known = frame["gene"].unique(maintain_order=True).to_list()
    genes = None if genes is None else _listed(genes)
    if genes == []:
        raise ValueError("`genes` is empty")
    if lost := [g for g in genes or [] if g not in set(known)]:
        raise ValueError(f"Not in the trends: {lost}")
    wanted = list(dict.fromkeys(genes or known))  # polars refuses a column twice
    blocks, shades = _branches(
        frame["branch"].unique(maintain_order=True).to_list(), lineages, colours
    )
    branches = [b for block in blocks for b in block]
    # the same step of pseudotime in every branch, so a longer branch is wider
    step = float(frame["pseudotime"].max()) / 100  # ty: ignore[invalid-argument-type]
    tables, times = [], []
    for branch in branches:
        of = frame.filter(branch=branch).sort("pseudotime")
        # a row per gene: with a column per gene the pivot takes five times as long
        wide = of.pivot("pseudotime", index="gene", values="expression")
        row = {g: i for i, g in enumerate(wide["gene"])}
        if lost := [g for g in wanted if g not in row]:
            raise ValueError(f"No fit in {branch!r} for: {lost[:5]}")
        time = of["pseudotime"].unique(maintain_order=True).to_numpy()
        at = np.arange(time[0], time[-1] + step / 2, step)
        values = wide.drop("gene").to_numpy()[[row[g] for g in wanted]]
        tables.append(np.stack([np.interp(at, time, v) for v in values]))
        times.append(at)
    every = np.concatenate(tables, axis=1)
    if not np.isfinite(every).all():
        raise ValueError("A gene has no fit over a whole branch")
    # where a gene is highest: at the start, or at the end of a branch
    ends = np.stack(
        [np.mean([t[:, 0] for t in tables], axis=0), *(t[:, -1] for t in tables)], 1
    )
    home = ends.argmax(axis=1)
    if genes is None:
        ranked = np.sort(ends, axis=1)
        ahead = ranked[:, -1] - ranked[:, -2]
        kept = [
            g
            for h in range(ends.shape[1])
            for g in sorted(np.flatnonzero(home == h), key=lambda g: -ahead[g])[
                :n_genes
            ]
        ]
    else:
        kept = list(range(len(wanted)))
    spread = every.std(axis=1, keepdims=True)
    scaled = (every - every.mean(axis=1, keepdims=True)) / np.where(
        spread > 0, spread, 1
    )
    first = np.cumsum([0, *(t.shape[1] for t in tables)])

    def turn(g: int) -> float:
        """When the gene rises above its middle, or for the start falls below it."""
        if home[g] == 0:
            lines = [scaled[g, a:b] for a, b in pairwise(first)]
            middle = (scaled[g].min() + scaled[g].max()) / 2
            return float(np.mean([(line >= middle).sum() for line in lines]))
        line = scaled[g, first[home[g] - 1] : first[home[g]]]
        return float(np.argmax(line >= (line.min() + line.max()) / 2))

    kept.sort(key=lambda g: (home[g], turn(g)))
    names = _symbols(known, feature_labels)
    shown = [names[wanted[g]] for g in kept]
    highest = dict(frame.group_by("gene").agg(pl.col("expression").max()).iter_rows())
    peaks = [f"{highest[wanted[g]]:.1f}" for g in kept]
    places = ["Start", *branches]
    rows = np.array([places[home[g]] for g in kept])
    present = [p for p in places if p in set(rows)]
    over = np.repeat(branches, [len(t) for t in times])
    time = np.concatenate(times)
    top = 3.0
    clipped = f"\nclipped at ±{top:g}" if np.abs(scaled[kept]).max() > top else ""
    wide = 0.012 * len(time)
    tall = max(0.105 * len(kept), 0.3)
    # where a name is longer than its block, all names of that side turn
    turned = any(
        1.1 * _width([b]) > max(wide, 0.6) * len(t) / len(time)
        for b, t in zip(branches, times, strict=True)
    )
    flat = any(1.1 * _width([p]) > tall * (rows == p).mean() for p in present)
    ma, mp = _marsilea()

    def build(wider: float = 0, taller: float = 0):
        board = ma.Heatmap(
            np.clip(scaled[kept], -top, top), cmap=DIVERGING, vmin=-top, vmax=top,
            label=f"Z-score{clipped}", cbar_kws=_key([-top, 0, top]),
            rasterized=True, width=max(wide + wider, 0.6),
            height=max(tall + taller, 0.3),
        )  # fmt: skip
        board.set_margin(0.03)
        if len(branches) > 1:
            board.group_cols(over, order=branches, spacing=0.012)
        if len(present) > 1:
            board.group_rows(rows, order=present, spacing=0.012)
        board.add_top(
            mp.ColorMesh(time[None], cmap="viridis", vmin=0, vmax=1,
                         label="Pseudotime", label_props={"visible": False},
                         cbar_kws=_key([0, 0.5, 1])),
            size=0.07, pad=0.03,
        )  # fmt: skip
        fill = {"Start": INK, **shades}
        bold = {"color": INK, "fontweight": "bold"}
        for add, of, names_of, angle, turns in (
            (board.add_top, over, branches, 90 if turned else 0, 90),
            (board.add_left, rows, present, 0 if flat else 90, 0),
        ):
            add(mp.Colors(of[None], palette=fill), size=0.07, pad=0.03, legend=False)
            add(
                mp.Chunk(names_of, fontsize=6, props=bold, rotation=angle, padding=2),
                pad=0.01,
                # marsilea measures them as if they were not bold
                size=1.1 * _width(names_of) + 0.06 if angle == turns else None,
            )
        board.add_right(
            mp.Labels(shown, align="left", fontsize=6, fontstyle="italic"), pad=0.03
        )
        if show_level:
            head = {"fontsize": 6, "rotation": 0, "color": GREY}
            board.add_right(
                mp.Labels(
                    peaks, align="right", fontsize=5, color=GREY, label="Peak",
                    label_loc="top", label_props=head,
                ),
                pad=0.06,
            )  # fmt: skip
        return board

    return _finish(build)
