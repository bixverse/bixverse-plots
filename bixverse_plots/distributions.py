"""One number per cell, compared between groups, in four kinds of plot.

They take the same arguments, so the same data can be drawn as any of them; the
violins can also say what share is above zero, and the boxes join donors. The
tests between groups are in `significance.py`.
"""

from collections.abc import Mapping
from itertools import pairwise
from typing import Any, NamedTuple, cast

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.cbook import violin_stats
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Patch

from bixverse_plots.dotplot import _density
from bixverse_plots.look import (
    GREY,
    INK,
    UP,
    Cells,
    Lineages,
    _arrange,
    _codes,
    _colours,
    _fills,
    _levels,
    _note,
    _open,
    _percent,
    _titled,
    _width,
)
from bixverse_plots.panels import _facets, atomic
from bixverse_plots.qc import (
    _CUT,
    _FEW,
    _above,
    _count_ticks,
    _cutoffs,
    _label,
    _limits,
    _long,
    _values,
)
from bixverse_plots.significance import (
    Adjust,
    Comparisons,
    Label,
    Test,
    _Ask,
    _checked,
    _folded,
    _heights,
    _over,
    _rows,
    _tested,
    _wide,
)

# the counts that bixverse makes: a long tail, so log10 unless told otherwise
_COUNTS = ("lib_size", "nnz")
# a box over no more values than this has every one of them drawn
_SHOWN = 50
# the cells under a raincloud, drawn at random; the flagged ones are all there
_DROPS = 300


class _Column(NamedTuple):
    """The values of one group, or of one part of a split group."""

    at: float
    wide: float  # the most a shape may take
    side: str
    colour: str
    values: np.ndarray
    flagged: np.ndarray  # by quality control, one per value
    donor: np.ndarray | None  # with `paired`, the number of each value's donor


def _table(
    x: Cells,
    group: str | None,
    variable: str | None,
    split: str | None,
    donor: str | None,
) -> tuple[pl.DataFrame, bool]:
    """The columns needed, and whether the variable is a gene."""
    if group is None or variable is None:
        raise ValueError("A table needs `groupby` and `variable`")
    # one column may be asked for twice, such as `groupby` that is also `split_by`
    obs = list(dict.fromkeys(c for c in (group, split, donor) if c is not None))
    frame = x if isinstance(x, pl.DataFrame) else x.obs(filtered=True)
    gene = variable not in frame.columns and not isinstance(x, pl.DataFrame)
    if gene:
        if missing := [c for c in obs if c not in frame.columns]:
            raise ValueError(f"Columns not in obs: {missing}")
        frame = bv.pl.extract_gene_expression(x, [variable], obs_cols=obs)
    if missing := [c for c in (*obs, variable) if c not in frame.columns]:
        raise ValueError(f"Neither in obs nor a gene: {missing}")
    table = frame.select(list(dict.fromkeys([*obs, variable]))).drop_nulls()
    if not table.height:
        raise ValueError(f"No cells with a value in all of: {[*obs, variable]}")
    return table, gene


def _distributions(
    shape: Any,
    x: bv.qc.CellQc | Cells,
    groupby: str | None,
    variable: str | None,
    split_by: str | None,
    log_scale: bool | None,
    lineages: Lineages | None,
    metric_labels: Mapping[str, str] | None,
    colours: Mapping[str, str] | None,
    ask: _Ask,
    detected: bool = False,
) -> np.ndarray:
    """The frame that all plots share; `shape` draws one column."""
    qc, gene, parts, donor, key = None, False, None, None, None
    pair = (
        ask.id if shape is _box and ask.paired else None
    )  # the column whose dots are joined
    _checked(ask, joins=shape is _box)
    if isinstance(x, bv.qc.CellQc):
        if ask.method or ask.paired:
            raise ValueError(
                "`method` and `paired` are for a table: a CellQc has cutoffs, and no "
                "groups to compare"
            )
        if groupby or split_by:
            raise ValueError(
                "`groupby` and `split_by` are for a table; a CellQc has "
                "its groups. Choose a metric with `variable=`."
            )
        if variable is not None and variable not in x.metrics:
            raise ValueError(f"Not a metric: {variable}. There is {list(x.metrics)}")
        qc, metrics = x, list(x.metrics) if variable is None else [variable]
        columns = {m: np.asarray(x.metrics[m], dtype=float) for m in metrics}
        groups = pl.Series([str(g) for g in x.groups])
    else:
        unit_of = ask.id
        table, gene = _table(x, groupby, variable, split_by, unit_of)
        if pair is not None:
            table = table.sort(pair)
        if unit_of is not None:
            key = _codes(table[unit_of], _levels(table[unit_of]))
            donor = key if pair is not None else None
        metrics = [cast(str, variable)]
        columns = {metrics[0]: table[metrics[0]].cast(pl.Float64).to_numpy()}
        groups = table[cast(str, groupby)]
        parts = None if split_by is None else table[split_by]
    levels = _levels(groups)
    if lineages is not None:
        levels = [t for family in _arrange(levels, lineages, None)[0] for t in family]
    of = _codes(groups, levels)
    if parts is None:
        halves, part_of = [""], np.zeros(len(of), int)
        fill = (
            list(_arrange(levels, lineages, colours)[1].values())
            if lineages
            else _fills(levels, colours)
        )
    else:
        halves = _levels(parts)
        part_of = _codes(parts, halves)
        fill = _colours(halves, colours)

    count, split = len(levels), len(halves)
    rain = shape is _raincloud
    least = max(0.42, 0.35 * split) if rain else max(0.32, 0.2 * split)
    slot = max(least, min(0.6, 2.6 / count))  # inches
    digits = len(f"{max(np.bincount(of * split + part_of)):,}")
    slot = max(slot, digits * 0.045 * split / 0.86 + 0.01)  # counts side by side
    extra = np.zeros(2)  # inches that the legend and p-values take, across and up
    if split_by:  # the data does not give up width for the legend
        extra[0] = _width([split_by, *halves]) + 0.25
    centres = [
        i + (j - (split - 1) / 2) * 0.86 / split
        for i in range(count)
        for j in range(split)
    ]
    marks, notes = [], []
    if ask.method is not None:
        log = metrics[0] in _COUNTS if log_scale is None else log_scale
        values, _ = _values(columns[metrics[0]], metrics[0], log)
        there = np.isfinite(values)
        column = (of * split + part_of)[there]
        marks, note = _tested(
            ask,
            values[there],
            column,
            None if key is None else key[there],
            levels,
            halves,
            split_by,
            "value" if isinstance(x, pl.DataFrame | bv.MetaCells) else "cell",
        )
        if left := int((~there).sum()):
            note = note.replace("\n", f"; without the {left:,} not drawn\n", 1)
            note += "" if "\n" in note else f"; without the {left:,} not drawn"
        notes.append(note)
        texts = [_wide([m.text]) + 0.06 for m in marks]
        # room for a p-value over a group
        over = [
            w
            for m, w in zip(marks, texts, strict=True)
            if split > 1 or len(m.columns) < 3
        ]
        slot = max([slot, *over])
        rows = _rows(marks, centres, [w / slot for w in texts])
        folded = _folded(note, 0.2 + slot * count + extra[0])
        extra[1] = _heights(marks, rows, 0)[-1] / 72 + 0.1 * (folded.count("\n") + 1)
    width = min(0.75 + slot * count + extra[0], 7.2)
    # no lower than a legend of many parts, which would flatten the plot
    height = max(1.9 + _long(levels), 0.5 + 0.15 * split) + extra[1]
    axes = _facets(len(metrics), width, height, max(1, int(7.2 // width)))
    figure = axes[0].figure
    across = figure.bbox.width / figure.get_figure(root=True).dpi
    room = across / min(len(metrics), max(1, int(7.2 // width))) - 0.75
    room = (room - extra[0]) / count
    for ax, metric in zip(axes, metrics, strict=True):
        log = metric in _COUNTS if log_scale is None else log_scale
        if detected and (qc is not None or log):
            raise ValueError(
                "`detected` counts the cells above zero, which a log scale and a "
                "CellQc do not have: pass a table and log_scale=False"
            )
        values, seen = _values(columns[metric], metric, log)
        drawn = np.isfinite(values)
        flagged = np.zeros(len(of), bool) if qc is None else qc.final(metric)
        # of a quality control every cell counts, drawn or not
        counted = drawn if qc is None else np.ones(len(of), bool)
        numbers = [
            [f"{(counted & (of == i) & (part_of == j)).sum():,}" for j in range(split)]
            for i in range(count)
        ]
        widest = max(len(n) for row in numbers for n in row)
        # inches of a digit; halves lie closer to their neighbours than groups do
        fits = widest * 0.045 < room * (0.86 if split > 1 else 1) / split
        shares = []  # with `detected`: where, which half, the text
        points: list[dict[int, tuple[float, float]]] = []  # by donor, per box
        written = 0.0  # points that the counts take over the axes
        for i in range(count):
            here = drawn & (of == i)
            if parts is not None:  # join the boxes of a group, not two groups
                points = []
            for j in range(split):
                step = 0.86 / split
                at = i + (j - (split - 1) / 2) * step
                cells = here & (part_of == j)
                key = None if donor is None else donor[cells]
                if key is not None:
                    if len(np.unique(key)) < len(key) or len(key) > _SHOWN:
                        raise ValueError(
                            f"`paired` needs one value per {pair} in each box, "
                            f"at most {_SHOWN}: average the cells first, or use "
                            "`violin_plot`, which does so for the test"
                        )
                    x_of = at + _sideways(key, step)
                    both = zip(x_of, values[cells], strict=True)
                    points.append(dict(zip(key.tolist(), both, strict=True)))
                if detected and cells.any():
                    share = float((values[cells] > 0).mean())
                    shares.append((at, i, j, _percent(share)))
                shape(
                    ax,
                    _Column(
                        at,
                        step,
                        ("low", "high")[j] if split == 2 else "both",
                        fill[i if parts is None else j],
                        values[cells],
                        flagged[cells],
                        key,
                    ),
                )
                if split > 1:  # flat, and a step higher where they would touch
                    # even two rows would touch
                    tall = widest * 0.045 >= room * min(1, 2 / split)
                    # alternate across groups too: with 3 parts the ends would meet
                    height = 3 if fits or tall else 3 + 7 * ((i * split + j) % 2)
                    _above(ax, at, numbers[i][j], height, GREY, "center", 90 * tall)
                    written = max(written, height + (3.3 * widest if tall else 6))
            for left, right in pairwise(points if parts is not None else points[-2:]):
                for name in left.keys() & right.keys():
                    ends = zip(left[name], right[name], strict=True)
                    ax.plot(*ends, color=GREY, linewidth=0.4, zorder=3.5)
            if split > 1:
                continue
            rows = [(numbers[i][0], GREY)]
            if qc is not None:  # counted from the calls, drawn or not
                rows.insert(0, (f"{flagged[of == i].sum():,}", UP))
                if ax is not axes[0]:  # the cells are the same in every panel
                    rows.pop()
            for row, (text, colour) in enumerate(rows):
                height = 3 + row * (8 if fits else 20)
                _above(ax, i, text, height, colour, "center", 0 if fits else 90)
                written = max(written, height + (6 if fits else 3.3 * widest))
        if qc is not None:
            names_of = [("Flagged", 3)]
            if ax is axes[0]:
                names_of.append(("Cells", 11 if fits else 23))
            for text, height in names_of:
                _above(ax, -0.68, text, height, GREY, "right", weight="bold")
        near: list[float] = []  # every cutoff, for the limits
        if qc is not None:
            own, hard = _cutoffs(qc, metric, log)
            for level, cuts in own.items():
                i = levels.index(level)
                for cut in cuts:
                    ax.plot([i - 0.44, i + 0.44], [cut] * 2, **_CUT)
            for cut in hard:
                ax.plot([-0.5, count - 0.5], [cut] * 2, **_CUT)
            near = [c for v in (*own.values(), hard) for c in v]
        low, high = _limits(seen, near)
        pad = 0.04 * (high - low) or 1.0
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlim(-0.6, count - 0.4)
        if detected:
            _shares(ax, shares, room, split)
        upright = max(map(len, levels)) * 0.055 > room
        ax.set_xticks(range(count), levels, rotation=90 if upright else 0)
        _open(ax)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(
            _label(metric, metric_labels, gene),
            fontstyle="italic" if gene else "normal",
        )
        if log or metric.startswith("log10_"):
            _count_ticks(ax)
        if log and qc is None and (lost := int((~drawn).sum())):
            zeros = not columns[metric][~drawn].any()  # nan counts as true
            what = "at 0" if zeros else "without a log"
            notes.insert(0, f"{lost:,} cells {what} not shown")
    if parts is not None:
        axes[0].legend(
            handles=[Patch(color=fill[j], label=h) for j, h in enumerate(halves)],
            loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=0.8,
            handleheight=0.8, title=_titled(str(split_by)), alignment="left",
        )  # fmt: skip
    if marks:
        ax = axes[0]
        root: Any = figure.get_figure(root=True)
        root.canvas.draw()  # the p-values need the final width of a group
        _over(ax, marks, centres, written)
        free = (figure.bbox.x1 - ax.get_window_extent().x0) / root.dpi - 0.05
        notes = [_folded(note, free) for note in notes]
    if notes:
        _note(axes[0], "\n".join(notes))
    return axes


def _shares(
    ax: Axes, shares: list[tuple[float, int, int, str]], room: float, split: int
) -> None:
    """The share of cells above zero, in a row of room made under the values."""
    widest = max(len(text) for *_, text in shares)
    touch = widest * 0.045 >= room * (0.86 if split > 1 else 1) / split
    # even two rows would touch, and % is wide
    tall = split > 1 and widest * 0.06 >= room * min(1, 2 / split)
    step = 7 * (touch and not tall)
    heights = [3 + step * ((i * split + j) % 2) for _, i, j, _ in shares]
    bottom, top = ax.get_ylim()
    seen_low = min(0.0, ax.dataLim.y0)
    rows = 0.22 if tall else 0.115 + 0.08 * (max(heights) - 3) / 7
    ax.set_ylim(bottom - rows * (top - bottom), top)
    # no tick in the room below zero, unless there are values
    ax.set_yticks([t for t in ax.get_yticks() if seen_low <= t <= top])
    edge = ax.get_xaxis_transform()
    style: dict[str, Any] = {"textcoords": "offset points", "va": "bottom"}
    for (at, _, _, text), height in zip(shares, heights, strict=True):
        ax.annotate(
            text, (at, 0), (0, height), edge, ha="center", fontsize=5.5, color=GREY,
            rotation=90 * tall, **style,
        )  # fmt: skip
    ax.annotate(
        "Cells > 0", (-0.68, 0), (0, 3), edge, ha="right", fontsize=5.5, color=GREY,
        fontweight="bold", annotation_clip=False, **style,
    )  # fmt: skip


def _sideways(key: np.ndarray, wide: float) -> np.ndarray:
    """A fixed place across the column per key, evenly spread rather than random."""
    return 0.5 * wide * ((key * 0.618034) % 1 - 0.5)


def _cells(ax: Axes, column: _Column) -> None:
    """The values as dots, spread evenly over the column rather than at random."""
    n = len(column.values)
    key = np.arange(n) if column.donor is None else column.donor
    ax.scatter(
        column.at + _sideways(key, column.wide),
        column.values, s=4, c=column.colour, linewidths=0, zorder=4,
        rasterized=n > 1_000,
    )  # fmt: skip


def _pale(colour: str, share: float) -> str:
    """The colour mixed with white, so that ink shows on it."""
    return to_hex(tuple(1 - share * (1 - np.array(to_rgb(colour)))))


def _body(
    ax: Axes, values: np.ndarray, at: float, wide: float, side: str, colour: str
) -> None:
    """The density of the values, both halves or one."""
    bodies = ax.violin(
        violin_stats([values], _density, points=200), [at], widths=wide,
        side=cast(Any, side), showextrema=False,
    )["bodies"]  # fmt: skip
    for body in cast("list[PolyCollection]", bodies):
        body.set(facecolor=colour, alpha=1, linewidth=0)


def _quartiles(ax: Axes, values: np.ndarray, at: float, wide: float, face: Any) -> None:
    """A box and its whiskers."""
    line = {"color": INK, "linewidth": 0.6}
    ax.boxplot(
        [values], positions=[at], widths=wide, manage_ticks=False,
        patch_artist=True, showcaps=False, showfliers=False,
        boxprops={"facecolor": face, "edgecolor": INK, "linewidth": 0.6},
        whiskerprops=line, medianprops=line | {"linewidth": 1.2}, zorder=3,
    )  # fmt: skip


def _shape(ax: Axes, column: _Column) -> float:
    """A whole violin, or one of two halves back to back, and its middle."""
    at, wide, side, colour, values, *_ = column
    if side == "both":
        _body(ax, values, at, wide, side, colour)
        return at
    way = 1 if side == "low" else -1
    _body(ax, values, at + way * (0.5 * wide - 0.012), 2 * wide, side, colour)
    return at + way * 0.36 * wide


def _violin(ax: Axes, column: _Column) -> None:
    """A violin with its quartiles as a bar and a dot."""
    if len(column.values) < _FEW:  # too few to have a shape
        return _cells(ax, column)
    at = _shape(ax, column)
    low, middle, high = np.percentile(column.values, [25, 50, 75])
    ax.plot(
        [at] * 2, [low, high], color=INK, lw=2 if column.side == "both" else 1.3,
        solid_capstyle="butt", zorder=3,
    )  # fmt: skip
    ax.scatter(
        [at], [middle], s=6, c="white", edgecolors=INK, linewidths=0.5, zorder=4,
        clip_on=False,
    )  # fmt: skip
    return None


def _violin_box(ax: Axes, column: _Column) -> None:
    """A violin with a white box inside."""
    if len(column.values) < _FEW:
        return _cells(ax, column)
    at = _shape(ax, column._replace(colour=_pale(column.colour, 0.65)))
    return _quartiles(
        ax, column.values, at, 0.14 if column.side == "both" else 0.08, "white"
    )


def _raincloud(ax: Axes, column: _Column) -> None:
    """Half a violin, a box and the cells, side by side."""
    at, wide, _, colour, values, flagged, _ = column
    if not len(values):
        return
    if len(values) >= _FEW:
        _body(ax, values, at - 0.07 * wide, 0.9 * wide, "low", colour)
    _quartiles(ax, values, at, 0.11 * wide, "white")
    rng = np.random.default_rng(0)
    good, bad = np.flatnonzero(~flagged), np.flatnonzero(flagged)
    good = rng.choice(good, min(_DROPS, len(good)), replace=False)
    for cells, shade in ((good, colour), (bad, UP)):
        ax.scatter(
            at + wide * rng.uniform(0.12, 0.46, len(cells)), values[cells], s=1.6,
            c=shade, linewidths=0, rasterized=True,
        )  # fmt: skip


def _box(ax: Axes, column: _Column) -> None:
    """Quartiles, whiskers and what lies beyond; every value if they are few."""
    values = column.values
    if not len(values):
        return
    _quartiles(
        ax, values, column.at, min(0.55, 0.8 * column.wide), _pale(column.colour, 0.35)
    )
    if len(values) <= _SHOWN:
        return _cells(ax, column)
    low, high = np.percentile(values, [25, 75])
    reach = 1.5 * (high - low)
    out = values[(values < low - reach) | (values > high + reach)]
    ax.scatter(
        np.full(len(out), column.at), out, s=1.2, c=column.colour, linewidths=0,
        rasterized=True,
    )  # fmt: skip
    return None


@atomic
@beartype
def violin_plot(
    x: bv.qc.CellQc | Cells,
    groupby: str | None = None,
    variable: str | None = None,
    *,
    split_by: str | None = None,
    log_scale: bool | None = None,
    lineages: Lineages | None = None,
    metric_labels: Mapping[str, str] | None = None,
    colours: Mapping[str, str] | None = None,
    detected: bool = False,
    method: Test | None = None,
    comparisons: Comparisons | None = None,
    ref_group: str | None = None,
    paired: bool = False,
    sample_key: str | None = None,
    p_adjust_method: Adjust = "holm",
    label: Label = "p.format",
) -> np.ndarray:
    """One violin per group: the shape, the quartiles and the median.

    Every cell counts and every violin is as wide as the others. The dark bar
    is the middle half of the cells and the white dot their median; the grey
    number is how many cells are drawn, with `split_by` one count per half. A
    group of fewer than ten cells is drawn cell by cell. `box_plot`,
    `violin_box_plot` and `raincloud_plot` take the same arguments.

    Args:
        x: The object, its `obs` table, or a `bixverse.qc.run_cell_qc` result,
            which adds its cutoffs as dashed lines and counts the flagged cells
            in red.
        groupby: The groups, side by side. An Enum sets the order.
        variable: An obs column of numbers or, from the object, a gene. A CellQc
            defaults to all its metrics, one panel each.
        split_by: An obs column, such as the condition, that splits every group:
            two levels share a violin, more stand side by side.
        log_scale: Draw log10 of the values, with ticks in counts. `None` does
            for `lib_size` and `nnz`.
        lineages: Lineage name to its cell types, which sets the order and the
            colours.
        metric_labels: Variable to axis label.
        colours: Colour per group, or per level of `split_by`.
        detected: Write under every violin, or half, the share of its cells
            above zero. Not for a CellQc or a log scale.
        method: Compare the groups, or with `split_by` the parts of every group.
            Two at a time: "wilcoxon" (rank-sum; signed-rank if paired) or "t-test"
            (Welch; paired). One p-value over all: "kruskal" (Kruskal-Wallis),
            "friedman" (its paired form) or "anova" (one-way). Two-sided, by SciPy,
            on what is drawn: log10 of the values on a log scale, without the zeros.
        comparisons: The pairs of names to compare, of groups or of parts. `None`
            compares every pair, up to ten. After a test over all they are optional
            and made by rank-sum, signed-rank or Welch's test.
        ref_group: One name that every other is compared with, instead of pairs.
        paired: Compare the same donors, or whatever `sample_key` names, in every
            group.
            Those that lack a group are left out and counted.
        sample_key: The column with the donor or sample. The `method` then compares
            one mean per donor. Cells of one donor are not independent: without
            `sample_key` every cell counts, and p-values are far too small.
        p_adjust_method: Adjust the p-values for their number: "holm", "bonferroni",
            "BH", "BY" or "none".
        label: "p.format" writes p-values; "p.signif" writes ns, *, **, *** and ****
            for 0.05, 0.01, 0.001 and 0.0001.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or gene is missing, `colours` or `lineages` miss
            a group, there is nothing to draw, `detected` comes with a CellQc
            or a log scale, or the `method` cannot be run.

    Examples:
        >>> violin_plot(sc, groupby="sample", variable="nnz")
        >>> violin_plot(sc, groupby="cell_type", variable="ISG15", split_by="condition")
    """
    return _distributions(
        _violin, x, groupby, variable, split_by, log_scale, lineages,
        metric_labels, colours,
        _Ask(
            method, comparisons, ref_group, paired, sample_key, p_adjust_method, label
        ),
        detected=detected,
    )  # fmt: skip


@atomic
@beartype
def box_plot(
    x: bv.qc.CellQc | Cells,
    groupby: str | None = None,
    variable: str | None = None,
    *,
    split_by: str | None = None,
    log_scale: bool | None = None,
    lineages: Lineages | None = None,
    metric_labels: Mapping[str, str] | None = None,
    colours: Mapping[str, str] | None = None,
    method: Test | None = None,
    comparisons: Comparisons | None = None,
    ref_group: str | None = None,
    paired: bool = False,
    sample_key: str | None = None,
    p_adjust_method: Adjust = "holm",
    label: Label = "p.format",
) -> np.ndarray:
    """One box per group: median, quartiles, whiskers and what lies beyond.

    Whiskers reach the last value within 1.5 times the height of the box. A box
    over at most 50 values, such as one per donor, has all of them drawn. The
    grey number is how many values, or cells, are drawn, with `split_by` one
    count per half. A gene that most cells lack has its box at zero: draw it
    with `violin_plot`.

    Args:
        x: The object, a table with one row per cell or sample, or a
            `bixverse.qc.run_cell_qc` result, which adds its cutoffs and counts
            the flagged cells in red.
        groupby: The groups, side by side. An Enum sets the order.
        variable: A column of numbers or, from the object, a gene. A CellQc
            defaults to all its metrics, one panel each.
        split_by: A column, such as the condition, that puts one box per level
            side by side in every group.
        log_scale: Draw log10 of the values, with ticks in counts. `None` does
            for `lib_size` and `nnz`.
        lineages: Lineage name to its cell types, which sets the order and the
            colours.
        metric_labels: Variable to axis label.
        colours: Colour per group, or per level of `split_by`.
        method: Compare the groups, or with `split_by` the parts of every group.
            Two at a time: "wilcoxon" (rank-sum; signed-rank if paired) or "t-test"
            (Welch; paired). One p-value over all: "kruskal" (Kruskal-Wallis),
            "friedman" (its paired form) or "anova" (one-way). Two-sided, by SciPy,
            on what is drawn: log10 of the values on a log scale, without the zeros.
        comparisons: The pairs of names to compare, of groups or of parts. `None`
            compares every pair, up to ten. After a test over all they are optional
            and made by rank-sum, signed-rank or Welch's test.
        ref_group: One name that every other is compared with, instead of pairs.
        paired: Compare the same donors, or whatever `sample_key` names, in every
            group,
            and join their dots from box to box, also without a `method`. Needs one
            value per donor in each box, at most 50. Donors that lack a group are
            left out of the test and counted.
        sample_key: The column with the donor or sample. The `method` then compares
            one mean per donor. Cells of one donor are not independent: without
            `sample_key` every cell counts, and p-values are far too small.
        p_adjust_method: Adjust the p-values for their number: "holm", "bonferroni",
            "BH", "BY" or "none".
        label: "p.format" writes p-values; "p.signif" writes ns, *, **, *** and ****
            for 0.05, 0.01, 0.001 and 0.0001.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or gene is missing, `colours` or `lineages` miss
            a group, there is nothing to draw, `paired` finds more than one
            value per donor in a box, or the `method` cannot be run.

    Examples:
        >>> box_plot(sc, groupby="sample", variable="nnz")
        >>> box_plot(
        ...     per_donor, groupby="cell_type", variable="ISG15", split_by="condition"
        ... )
    """
    return _distributions(
        _box, x, groupby, variable, split_by, log_scale, lineages,
        metric_labels, colours,
        _Ask(
            method, comparisons, ref_group, paired, sample_key, p_adjust_method, label
        ),
    )  # fmt: skip


@atomic
@beartype
def violin_box_plot(
    x: bv.qc.CellQc | Cells,
    groupby: str | None = None,
    variable: str | None = None,
    *,
    split_by: str | None = None,
    log_scale: bool | None = None,
    lineages: Lineages | None = None,
    metric_labels: Mapping[str, str] | None = None,
    colours: Mapping[str, str] | None = None,
    detected: bool = False,
    method: Test | None = None,
    comparisons: Comparisons | None = None,
    ref_group: str | None = None,
    paired: bool = False,
    sample_key: str | None = None,
    p_adjust_method: Adjust = "holm",
    label: Label = "p.format",
) -> np.ndarray:
    """One violin per group with a box inside: shape, quartiles and whiskers.

    The white box holds the middle half of the cells, its line is the median and
    the whiskers reach the last cell within 1.5 times the height of the box. The
    violin covers every cell; the grey number is how many cells are drawn, with
    `split_by` one count per half. A group of fewer than ten cells is drawn cell
    by cell.

    Args:
        x: The object, its `obs` table, or a `bixverse.qc.run_cell_qc` result,
            which adds its cutoffs as dashed lines and counts the flagged cells
            in red.
        groupby: The groups, side by side. An Enum sets the order.
        variable: An obs column of numbers or, from the object, a gene. A CellQc
            defaults to all its metrics, one panel each.
        split_by: An obs column, such as the condition, that splits every group:
            two levels share a violin, more stand side by side.
        log_scale: Draw log10 of the values, with ticks in counts. `None` does
            for `lib_size` and `nnz`.
        lineages: Lineage name to its cell types, which sets the order and the
            colours.
        metric_labels: Variable to axis label.
        colours: Colour per group, or per level of `split_by`.
        detected: Write under every violin, or half, the share of its cells
            above zero. Not for a CellQc or a log scale.
        method: Compare the groups, or with `split_by` the parts of every group.
            Two at a time: "wilcoxon" (rank-sum; signed-rank if paired) or "t-test"
            (Welch; paired). One p-value over all: "kruskal" (Kruskal-Wallis),
            "friedman" (its paired form) or "anova" (one-way). Two-sided, by SciPy,
            on what is drawn: log10 of the values on a log scale, without the zeros.
        comparisons: The pairs of names to compare, of groups or of parts. `None`
            compares every pair, up to ten. After a test over all they are optional
            and made by rank-sum, signed-rank or Welch's test.
        ref_group: One name that every other is compared with, instead of pairs.
        paired: Compare the same donors, or whatever `sample_key` names, in every
            group.
            Those that lack a group are left out and counted.
        sample_key: The column with the donor or sample. The `method` then compares
            one mean per donor. Cells of one donor are not independent: without
            `sample_key` every cell counts, and p-values are far too small.
        p_adjust_method: Adjust the p-values for their number: "holm", "bonferroni",
            "BH", "BY" or "none".
        label: "p.format" writes p-values; "p.signif" writes ns, *, **, *** and ****
            for 0.05, 0.01, 0.001 and 0.0001.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or gene is missing, `colours` or `lineages` miss
            a group, there is nothing to draw, `detected` comes with a CellQc
            or a log scale, or the `method` cannot be run.

    Examples:
        >>> violin_box_plot(sc, groupby="sample", variable="nnz")
        >>> violin_box_plot(
        ...     sc, groupby="cell_type", variable="ISG15", split_by="condition"
        ... )
    """
    return _distributions(
        _violin_box, x, groupby, variable, split_by, log_scale, lineages,
        metric_labels, colours,
        _Ask(
            method, comparisons, ref_group, paired, sample_key, p_adjust_method, label
        ),
        detected=detected,
    )  # fmt: skip


@atomic
@beartype
def raincloud_plot(
    x: bv.qc.CellQc | Cells,
    groupby: str | None = None,
    variable: str | None = None,
    *,
    split_by: str | None = None,
    log_scale: bool | None = None,
    lineages: Lineages | None = None,
    metric_labels: Mapping[str, str] | None = None,
    colours: Mapping[str, str] | None = None,
    method: Test | None = None,
    comparisons: Comparisons | None = None,
    ref_group: str | None = None,
    paired: bool = False,
    sample_key: str | None = None,
    p_adjust_method: Adjust = "holm",
    label: Label = "p.format",
) -> np.ndarray:
    """One raincloud per group: half a violin, a box and the cells.

    The violin and the box are those of `violin_box_plot`, of all cells. The dots
    are 300 cells drawn at random; the grey number is how many cells are drawn,
    with `split_by` one count per half. With a CellQc the flagged cells are drawn
    too, all of them, in red and counted in red over the plot.

    Args:
        x: The object, its `obs` table, or a `bixverse.qc.run_cell_qc` result,
            which adds its cutoffs as dashed lines and the flagged cells in red.
        groupby: The groups, side by side. An Enum sets the order.
        variable: An obs column of numbers or, from the object, a gene. A CellQc
            defaults to all its metrics, one panel each.
        split_by: An obs column, such as the condition, that splits every group in
            two or more rainclouds.
        log_scale: Draw log10 of the values, with ticks in counts. `None` does
            for `lib_size` and `nnz`.
        lineages: Lineage name to its cell types, which sets the order and the
            colours.
        metric_labels: Variable to axis label.
        colours: Colour per group, or per level of `split_by`.
        method: Compare the groups, or with `split_by` the parts of every group.
            Two at a time: "wilcoxon" (rank-sum; signed-rank if paired) or "t-test"
            (Welch; paired). One p-value over all: "kruskal" (Kruskal-Wallis),
            "friedman" (its paired form) or "anova" (one-way). Two-sided, by SciPy,
            on what is drawn: log10 of the values on a log scale, without the zeros.
        comparisons: The pairs of names to compare, of groups or of parts. `None`
            compares every pair, up to ten. After a test over all they are optional
            and made by rank-sum, signed-rank or Welch's test.
        ref_group: One name that every other is compared with, instead of pairs.
        paired: Compare the same donors, or whatever `sample_key` names, in every
            group.
            Those that lack a group are left out and counted.
        sample_key: The column with the donor or sample. The `method` then compares
            one mean per donor. Cells of one donor are not independent: without
            `sample_key` every cell counts, and p-values are far too small.
        p_adjust_method: Adjust the p-values for their number: "holm", "bonferroni",
            "BH", "BY" or "none".
        label: "p.format" writes p-values; "p.signif" writes ns, *, **, *** and ****
            for 0.05, 0.01, 0.001 and 0.0001.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or gene is missing, `colours` or `lineages` miss
            a group, there is nothing to draw, or the `method` cannot be run.

    Examples:
        >>> raincloud_plot(sc, groupby="sample", variable="nnz")
        >>> raincloud_plot(
        ...     sc, groupby="cell_type", variable="ISG15", split_by="condition"
        ... )
    """
    return _distributions(
        _raincloud, x, groupby, variable, split_by, log_scale, lineages,
        metric_labels, colours,
        _Ask(
            method, comparisons, ref_group, paired, sample_key, p_adjust_method, label
        ),
    )  # fmt: skip
