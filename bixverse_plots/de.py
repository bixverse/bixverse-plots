"""Volcano plot of differential expression results."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import Normalize, to_rgba
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MaxNLocator
from scipy.optimize import linear_sum_assignment

from bixverse_plots.dotplot import _colour_key, _dots, _frame
from bixverse_plots.labels import _boxed_labels
from bixverse_plots.look import (
    DIVERGING,
    DOWN,
    GREY,
    INK,
    UP,
    Kind,
    _codes,
    _levels,
    _pick,
    _plottable,
    _sides,
    _width,
)
from bixverse_plots.panels import Plot, _new_axes, _new_figure, atomic
from bixverse_plots.trends import _symbols

_COLOURS = ("#cfcfca", DOWN, UP)  # not significant, down, up
_SHOULDER = 1.04  # where lines to names turn flat, in widths of the volcano


@atomic
@beartype
def volcano_plot(
    frame: pl.DataFrame,
    *,
    label_col: str = "feature_id",
    log_fc: str = "log_fc",
    fdr: str = "fdr",
    fdr_threshold: float | int = 0.05,
    lfc_threshold: float | int = 1.0,
    n_genes: int = 5,
    highlight: str | Sequence[str] | None = None,
    label_size: float | int = 5,
    feature_labels: Mapping[str, str] | None = None,
    groups: tuple[str, str] | None = None,
    kind: Kind = "genes",
    rasterized: bool | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Fold change against significance, with the top genes labelled.

    Blue genes are down and red ones up: they pass both cutoffs, which are the
    dashed lines. All others are grey. The legend counts the genes down and up,
    and the note under the axes gives the total and the fdr cutoff.

    The defaults fit `bixverse.de.run_edger_ql`. For `find_markers` use
    `log_fc="lfc", label_col="gene_id"`. Nothing is tested here.

    Each side of the x axis ends just past its own most extreme gene under
    `fdr_threshold`, with room for the names where genes are labelled. Genes
    further out are drawn as triangles on the edges, and genes with an fdr of
    zero as triangles at the top.

    Args:
        frame: One row per gene. Rows without a fold change or fdr are dropped.
        label_col: Gene name column.
        log_fc: Log fold change column.
        fdr: Adjusted p value column, drawn as `-log10`. Zeros are drawn at the
            smallest value above zero, or at `fdr_threshold` if that is smaller.
        fdr_threshold: Significant genes are below this.
        lfc_threshold: Significant genes change at least this much either way.
        n_genes: How many significant genes to label each way, up and down,
            most significant first.
        highlight: Label exactly these genes instead.
        feature_labels: Gene name to the name to print. Genes left out lose an
            Ensembl suffix, unless two genes would then share a name.
        label_size: Gene name size in points.
        groups: The two groups compared, to say under the x axis which is
            higher on each side, for instance `("ctrl", "stim")`. The first
            is the group higher where the fold change is negative.
        kind: `"activity"` if the rows are activity scores of transcription
            factors or pathways, not genes: the plot then says score instead of
            fold change, and names are not in italics.
        rasterized: Draw the points as one picture inside a PDF or SVG; text and
            lines stay sharp. `None` does so above 10,000 genes. The file gets
            smaller only with about 15,000 genes or more.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or a highlighted gene is missing, or `n_genes` is
            below 0.

    Examples:
        >>> res = bv.de.run_edger_ql(
        ...     counts, design=design, feature_ids=genes, coef="stim"
        ... )
        >>> ax = volcano_plot(res)
    """
    if n_genes < 0:
        raise ValueError("`n_genes` must be 0 or more")
    data = _plottable(frame, (log_fc, fdr, label_col), (log_fc, fdr))
    change = data[log_fc].to_numpy().astype(float)
    adjusted = data[fdr].to_numpy().astype(float)
    height = _height(adjusted, fdr_threshold)
    below = adjusted < fdr_threshold
    significant = below & (np.abs(change) >= lfc_threshold)
    classes = significant * (1 + (change > 0))

    # each side stops just past its own most extreme gene under the fdr threshold,
    # and no closer to zero than 1, so that other genes cannot stretch it
    low, high = -np.inf, np.inf
    if below.any():
        least = max(lfc_threshold, 1)
        low = -1.08 * max(-change[below].min(), least)
        high = 1.08 * max(change[below].max(), least)
        if n_genes or highlight:  # room for the boxes, off the connectors
            room = 0.1 * (high - low)
            low, high = low - room, high + room
    shown = np.clip(change, low, high)
    if ax is None:
        ax = _new_axes(120 / 25.4, 105 / 25.4)
    off_scale, zero = shown != change, adjusted <= 0
    if rasterized is None:
        rasterized = len(data) > 10_000
    handles = _draw_classes(
        ax, shown, height, change, classes, off_scale, zero, rasterized
    )
    if below.any():
        ax.set_xlim(low, high)
    # the fdr line stays in view even when no gene reaches it
    if (tallest := max(height.max(initial=0), -np.log10(fdr_threshold))) > 0:
        ax.set_ylim(-0.03 * tallest, 1.12 * tallest)  # headroom for the names
    cut: dict[str, Any] = {"color": GREY, "lw": 0.5, "ls": (0, (4, 3))}
    ax.axhline(-np.log10(fdr_threshold), **cut)
    if lfc_threshold > 0:
        for edge in (-lfc_threshold, lfc_threshold):
            ax.axvline(edge, **cut)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, steps=[1, 2, 5, 10]))
    # only an edgeR result (it has log_cpm) is known to be log2
    log = r"log$_2$" if "log_cpm" in frame.columns else "log"
    genes = kind == "genes"
    ax.set_xlabel(f"{log} fold change" if genes else "Activity score")
    p_name = "FDR" if fdr == "fdr" else fdr
    ax.set_ylabel("\N{MINUS SIGN}log$_{10}$ " + p_name)

    total = f"{len(data):,} {'genes' if genes else 'scores'}"
    note = f"{total}, {p_name} < {fdr_threshold:g}"
    _, down, up = np.bincount(classes, minlength=3)
    key = ax.legend(
        handles[1:], [f"Down ({down:,})", f"Up ({up:,})"], loc="lower center",
        bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False, fontsize=7,
        markerscale=1.6, handlelength=1, handletextpad=0.3, columnspacing=1.5,
    )  # fmt: skip
    key.set_gid("own")  # classes of genes, not colours that other plots share
    ax.annotate(
        note, (1, 0), xycoords=("axes fraction", ax.xaxis.label), xytext=(0, -1),
        textcoords="offset points", ha="right", va="top", fontsize=6, color=GREY,
    )  # fmt: skip
    if groups:
        _sides(ax, groups)

    picked = _pick(
        data[label_col], adjusted, change, significant, n_genes, highlight, label_col
    )
    colours = [_COLOURS[i] for i in classes]
    names = data[label_col].cast(pl.String).gather(picked.tolist()).to_list()
    shown_as = _symbols(
        frame[label_col].cast(pl.String).drop_nulls().to_list(), feature_labels
    )
    names = [shown_as.get(n, n) for n in names]
    _label_genes(
        ax, names, shown, height, colours, picked, label_size,
        italic=genes, triangles=off_scale | zero, rasterized=rasterized,
    )  # fmt: skip
    return ax


@beartype
def volcano_heatmap_plot(
    frame: pl.DataFrame,
    by_group: pl.DataFrame | None = None,
    *,
    contrast: str = "cell_type",
    pct: str | None = None,
    label_col: str = "feature_id",
    log_fc: str = "log_fc",
    fdr: str = "fdr",
    fdr_threshold: float | int = 0.05,
    lfc_threshold: float | int = 1.0,
    n_genes: int = 10,
    highlight: str | Sequence[str] | None = None,
    feature_labels: Mapping[str, str] | None = None,
    groups: tuple[str, str] | None = None,
    rasterized: bool | None = None,
) -> Plot:
    """A volcano plot with a line from each named gene to its row of a heatmap.

    The names stand in one column beside the volcano, up genes above down genes,
    red and blue like their points; a gene under the cutoffs is grey. With
    `by_group`, each name starts a row: the fold change of the gene in every
    group, for instance every cell type, red up and blue down on a scale as long
    on both sides. With `pct` the tiles become dots, sized by the percent of
    cells expressing the gene. A cross is a gene without a value in that group,
    mostly because too few cells expressed it to be tested. No p-value is shown
    beside the names: colour says how large a change is, not how certain.
    Nothing is tested here.

    Args:
        frame: The comparison of the volcano plot, one row per gene.
        by_group: The same comparison done in every group, one row per gene and
            group, with the columns `label_col`, `log_fc` and `contrast`.
        contrast: Column of `by_group` with the group. An Enum sets the order.
        pct: Column of `by_group` with the percent of cells expressing the gene,
            0 to 100, to draw dots of that size instead of tiles.
        label_col: Gene name column, in both tables.
        log_fc: Log fold change column, in both tables.
        fdr: Adjusted p value column of `frame`.
        fdr_threshold: Significant genes are below this.
        lfc_threshold: Significant genes change at least this much either way.
        n_genes: How many significant genes to name each way, up and down, most
            significant first.
        highlight: Name exactly these genes instead.
        feature_labels: Gene name to the name to print.
        groups: The two groups compared, to say under the volcano which is
            higher on each side, for instance `("ctrl", "stim")`. The first
            is the group higher where the fold change is negative.
        rasterized: Draw the points of the volcano as one picture inside a PDF
            or SVG, as in `volcano_plot`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or a highlighted gene is missing, `n_genes` is
            below 0, there is no gene to name, `by_group` has none of the genes,
            a gene has more than one row in a group, or `pct` is outside 0 to 100.

    Examples:
        >>> volcano_heatmap_plot(res, by_cell_type, contrast="cell_type")
        >>> volcano_heatmap_plot(res, highlight=["ISG15", "CD14"])
    """
    if n_genes < 0:
        raise ValueError("`n_genes` must be 0 or more")
    data = _plottable(frame, (log_fc, fdr, label_col), (log_fc, fdr))
    change = data[log_fc].to_numpy().astype(float)
    adjusted = data[fdr].to_numpy().astype(float)
    significant = (adjusted < fdr_threshold) & (np.abs(change) >= lfc_threshold)
    text = data[label_col].cast(pl.String)
    picked = _pick(text, adjusted, change, significant, n_genes, highlight, label_col)
    # a name that stands twice is named once, by its most significant row
    best = picked[np.argsort(adjusted[picked], kind="stable")]
    picked = best[text.gather(best.tolist()).is_first_distinct().to_numpy()]
    if not len(picked):
        raise ValueError(
            "No gene to show: lower the cutoffs or name some with `highlight`"
        )
    genes = text.gather(picked.tolist()).to_list()

    if pct and by_group is None:
        raise ValueError("`pct` needs `by_group`")
    columns: list[str] = []
    table = size = np.empty((0, 0))
    if by_group is not None:
        needed = (label_col, contrast, log_fc, *([pct] if pct else []))
        if missing := [c for c in needed if c not in by_group.columns]:
            raise ValueError(f"Columns not in by_group: {missing}")
        values = _plottable(by_group, needed, (log_fc,))
        values = values.drop_nulls([label_col, contrast])
        values = values.filter(pl.col(label_col).cast(pl.String).is_in(genes))
        if not values.height:
            raise ValueError("`by_group` has none of the genes named in the volcano")
        if values.select(label_col, contrast).is_duplicated().any():
            raise ValueError(f"A gene has more than one row in one `{contrast}`")
        columns = _levels(by_group[contrast])  # also those that tested none
        table = np.full((len(genes), len(columns)), np.nan)
        rows = _codes(values[label_col].cast(pl.String), genes)
        at = rows, _codes(values[contrast], columns)
        table[at] = values[log_fc]
        if pct:
            size = np.zeros(table.shape)
            share = values[pct].cast(pl.Float64).to_numpy()  # null is nan
            if not ((share >= 0) & (share <= 100)).all():
                raise ValueError(f"`{pct}` must be a percent, 0 to 100, in every row")
            size[at] = share

    shown_as = _symbols(
        frame[label_col].cast(pl.String).drop_nulls().to_list(), feature_labels
    )
    named = [shown_as.get(g, g) for g in genes]
    x, y = change[picked], _height(adjusted, fdr_threshold)[picked]
    colours = [
        (UP if c > 0 else DOWN) if passes else GREY
        for c, passes in zip(x, significant[picked], strict=True)
    ]
    # only an edgeR result (it has log_cpm) is known to be log2
    log = r"log$_2$" if "log_cpm" in frame.columns else "log"

    def draw() -> Axes:
        # inches: volcano, room for the lines, names, dots
        widths = [3.2, 0.5, _width(named) + 0.08]
        if columns:
            widths.append(0.17 * len(columns))
        # taller for long names under the columns, so that the rows keep their room
        below = max(0.0, _width(columns) - 0.7) if columns else 0.0
        height = max(3.5, 0.16 * len(genes) + 1.2) + below
        figure = _new_figure(sum(widths) + (1.3 if columns else 0.5), height)
        axes = figure.subplots(1, len(widths), width_ratios=widths)
        volcano, gap, names, *matrix = axes
        volcano_plot(
            frame, label_col=label_col, log_fc=log_fc, fdr=fdr,
            fdr_threshold=fdr_threshold, lfc_threshold=lfc_threshold, n_genes=0,
            groups=groups, rasterized=rasterized, ax=volcano,
        )  # fmt: skip
        gap.set_axis_off()
        names.set_axis_off()

        low, high = volcano.get_xlim()
        start = np.clip(x, low, high)
        # no ring on a triangle, which says that the gene is further out
        ringed = (start == x) & (adjusted[picked] > 0)
        volcano.scatter(
            start, y, s=np.where(ringed, 12, 0), c=colours, edgecolors=INK,
            linewidths=0.5,
        )  # fmt: skip
        # up above down, and inside each the order whose lines are shortest, which
        # then do not cross: exactly so, as they end on one line in the volcano's axes
        bottom, top = volcano.get_ylim()
        spots = np.column_stack(
            [(start - low) / (high - low), (y - bottom) / (top - bottom)]
        )
        # a row is never taller than a sixth, or one gene is a tile as tall as the plot
        spare = max(6 - len(genes), 0) / 2
        rows = (len(genes) - 0.5 + spare, -0.5 - spare)
        slots = 1 - (np.arange(len(genes)) + 0.5 + spare) / (len(genes) + 2 * spare)
        order = np.empty(len(genes), dtype=int)
        first = 0
        for rising in (True, False):
            own = np.flatnonzero((x > 0) == rising)
            here = slots[first : first + len(own)]
            ends = np.column_stack([np.full(len(own), _SHOULDER), here])
            length = np.linalg.norm(spots[own, None] - ends[None], axis=2)
            gene, row = linear_sum_assignment(length)
            order[first + row] = own[gene]
            first += len(own)

        names.set_xlim(0, 1)
        names.set_ylim(rows)
        for row, i in enumerate(order):
            names.text(
                0.04, row, named[i], va="center", fontsize=6, fontstyle="italic",
                color=colours[i],
            )  # fmt: skip
            shoulder = (_SHOULDER, slots[row])
            for a, b, from_, to in (
                ((start[i], y[i]), shoulder, volcano.transData, volcano.transAxes),
                (shoulder, (0, row), volcano.transAxes, names.transData),
            ):
                link = ConnectionPatch(
                    a, b, from_, to, color=colours[i], linewidth=0.4, alpha=0.6
                )
                link.set_in_layout(False)
                figure.add_artist(link)

        if matrix:
            shares = size[order] if pct else None
            _gene_rows(matrix[0], table[order], shares, columns, log)
            matrix[0].set_ylim(rows)
        return volcano

    return Plot(draw)


def _gene_rows(
    ax: Axes,
    table: np.ndarray,
    size: np.ndarray | None,
    columns: list[str],
    log: str,
) -> None:
    """A row per gene and a column per group, a cross where there is no value.

    Tiles, or with `size` dots. Plain matplotlib, so that lines can meet the rows.
    """
    # the names of the columns stay under the last row, also where rows are spare;
    # first, as moving a spine resets the ticks
    ax.spines["bottom"].set_position(("data", len(table) - 0.5))
    _frame(ax, columns, len(table), style="normal")
    ax.set_yticks([])
    there = ~np.isnan(table)
    top = float(np.abs(table[there]).max()) or 1.0
    title = f"{log} fold change"
    if size is None:
        norm = Normalize(-top, top)
        ax.pcolormesh(
            np.arange(len(columns) + 1) - 0.5, np.arange(len(table) + 1) - 0.5,
            np.ma.masked_invalid(table), cmap=DIVERGING, norm=norm,
            edgecolors="white", linewidth=0.5,
        )  # fmt: skip
        _colour_key(ax, norm, DIVERGING, title)
    else:
        ys, xs = np.nonzero(there)
        _dots(
            ax, xs, ys, size[there], table[there], DIVERGING, title, "cells",
            limits=(-top, top),
        )  # fmt: skip
    if not there.all():
        ys, xs = np.nonzero(~there)
        ax.scatter(xs, ys, marker="x", s=6, color=GREY, linewidths=0.5)
        ax.annotate(
            "\N{MULTIPLICATION SIGN}: not tested", (1, -0.5),
            xycoords=("axes fraction", "data"),
            xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
            fontsize=5.5, color=GREY,
        )  # fmt: skip


def _height(adjusted: np.ndarray, fdr_threshold: float) -> np.ndarray:
    """`-log10`; zeros at the smallest value above zero, or at the threshold."""
    above = adjusted[adjusted > 0]
    floor = min(above.min(), fdr_threshold) if len(above) else 1e-300
    return -np.log10(np.maximum(adjusted, floor))


@beartype
def _draw_classes(
    ax: Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    change: np.ndarray,
    classes: np.ndarray,
    off_scale: np.ndarray,
    at_top: np.ndarray,
    rasterized: bool,
) -> list[PathCollection]:
    """One scatter per class, returned in the order of `_COLOURS`.

    Genes beyond the fold change axis (never past the fdr threshold) become
    triangles on its edges, and genes `at_top` (fdr of zero) triangles pointing
    up.
    """
    handles = []
    for index, colour in enumerate(_COLOURS):
        mask = (classes == index) & ~off_scale & ~at_top
        handles.append(
            ax.scatter(
                xs[mask],
                ys[mask],
                s=7,
                facecolors=to_rgba(colour, 0.6),
                edgecolors=colour,
                linewidths=0.2,
                rasterized=rasterized,
            )
        )
    edges = (off_scale & (change < 0), off_scale & (change > 0), at_top & ~off_scale)
    for marker, edge in zip("<>^", edges, strict=True):
        if edge.any():
            ax.scatter(
                xs[edge],
                ys[edge],
                s=8,
                marker=marker,
                color=[_COLOURS[i] for i in classes[edge]],
                linewidths=0,
                clip_on=False,
            )
    return handles


@beartype
def _label_genes(
    ax: Axes,
    names: list[str],
    xs: np.ndarray,
    ys: np.ndarray,
    colours: list[str],
    picked: np.ndarray,
    size: float | int,
    *,
    italic: bool = True,
    triangles: np.ndarray | None = None,
    rasterized: bool | None = None,
) -> None:
    """Boxed gene names off the points, outlined in the colour of their point."""
    if not len(picked):
        return
    # a ring, or the point cannot be told from those around it; it would stick out
    # of a triangle, which is seen without one
    size_of = 9 if triangles is None else np.where(triangles[picked], 0, 9)
    ax.scatter(
        xs[picked], ys[picked], s=size_of, facecolors=[colours[i] for i in picked],
        edgecolors=INK, linewidths=0.6, zorder=3, gid="named",
        rasterized=len(xs) > 10_000 if rasterized is None else rasterized,
    )  # fmt: skip
    ax.margins(0.15)  # room for the boxes where no limit is set
    _boxed_labels(
        ax,
        xs[picked],
        ys[picked],
        names,
        [colours[i] for i in picked],
        size,
        avoid_x=xs,
        avoid_y=ys,
        tidy_lines=False,  # twenty genes do not fit with those rules
        min_distance=0.02,  # short connectors, each name next to its dot
        fontstyle="italic" if italic else "normal",  # italic is for genes
    )
