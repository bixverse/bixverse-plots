"""Quality control, sample by sample. The cutoffs are those of `bixverse.qc`."""

import textwrap
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.mlab import GaussianKDE
from matplotlib.ticker import MaxNLocator

from bixverse_plots.look import (
    GREY,
    UP,
    Cells,
    Scale,
    _bar,
    _codes,
    _fills,
    _levels,
    _note,
    _numbers,
    _obs,
    _open,
    _rail,
    _subtitle,
)
from bixverse_plots.panels import _facets, _new_axes, atomic

# fewer cells than this have no shape to estimate: they are drawn one by one
_FEW = 10
Direction = Literal["twosided", "below", "above"]
_NAMES = {
    "lib_size": "UMIs per cell",
    "nnz": "Genes per cell",
    "mito": "Mitochondrial share",
}
_CUT = {"color": UP, "linewidth": 0.6, "linestyle": (0, (3, 2))}


def _count_ticks(ax: Axes, axis: str = "y") -> None:
    """Counts on an axis that holds their log10, or has a log scale."""
    line = ax.yaxis if axis == "y" else ax.xaxis
    view = line.get_view_interval()
    log = line.get_scale() == "log"
    low, high = np.log10(view) if log else view
    ticks = [m * 10**k for k in range(-4, 8) for m in (1, 2, 5)]
    ticks = [t for t in ticks if low <= np.log10(t) <= high]
    # as many as fit across, also on a y axis: one metric has the same ticks on both
    if len(ticks) > 5:
        tens = [t for t in ticks if f"{t:e}".startswith("1.")]
        if len(tens) < 4:  # decades alone leave nothing to read a cutoff against
            threes = [m * 10**k for k in range(-4, 8) for m in (1, 3)]
            threes = [t for t in threes if low <= np.log10(t) <= high]
            tens = threes if len(threes) <= 6 else tens
        ticks = tens
    if len(ticks) < 3 and high - low < 1:  # linear ticks bunch over more
        nice = MaxNLocator(4).tick_values(10**low, 10**high)
        ticks = [t for t in nice if t > 0 and low <= np.log10(t) <= high]
    line.set_ticks(ticks if log else np.log10(ticks), [f"{t:,.10g}" for t in ticks])
    line.set_view_interval(*view, ignore=True)


def _calls(
    x: bv.qc.CellQc | Cells,
    grouping_column: str | None,
    variable: str | None,
    direction: Direction,
    threshold: float,
    log_scale: bool | None,
) -> tuple[bv.qc.CellQc, list[str], bool, list[str]]:
    """The calls, the metrics, whether to take log10 and an Enum's order.

    A table on a log scale is called on its log10, so that is the metric.
    """
    if isinstance(x, bv.qc.CellQc):
        if grouping_column is not None:
            raise ValueError(
                "`grouping_column` is for a table; a CellQc has its groups. "
                "Choose a metric with `variable=`."
            )
        if variable is not None and variable not in x.metrics:
            raise ValueError(f"Not a metric: {variable}. There is {list(x.metrics)}")
        shown = list(x.metrics) if variable is None else [variable]
        return x, shown, bool(log_scale), []
    if grouping_column is None or variable is None:
        raise ValueError("A table needs `grouping_column` and `variable`")
    obs = _finite(_obs(x, [grouping_column, variable]), variable)
    groups = obs[grouping_column]
    order = _levels(groups) if isinstance(groups.dtype, pl.Enum) else []
    metric, values = variable, obs[variable].to_numpy()
    if not variable.startswith("log10") if log_scale is None else log_scale:
        metric, values = f"log10_{variable}", _scaled(values, True)
        by_sample = pl.DataFrame({"sample": groups, "value": values})
        middles = by_sample.group_by("sample").agg(pl.col("value").median())
        if np.isnan(values).any() or not middles["value"].is_finite().all():
            raise ValueError(
                f"{variable} is negative, or zero in half of a sample, so it has "
                "no cutoffs on a log scale: pass log_scale=False"
            )
    qc = bv.qc.run_cell_qc(
        {metric: values},
        np.arange(obs.height),
        groups=groups.cast(str).to_list(),
        directions={metric: direction},
        threshold=float(threshold),
    )
    return qc, [metric], False, order


def _finite(obs: pl.DataFrame, variable: str) -> pl.DataFrame:
    """The cells with a number: bixverse cannot take the others."""
    return obs.filter(pl.col(variable).cast(pl.Float64).is_finite())


def _scaled(values: np.ndarray | Sequence[float], log: bool) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(values) if log else values


def _values(
    metric_values: np.ndarray | Sequence[float], metric: str, log: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The metric as drawn, and those of its values that can be."""
    values = _scaled(metric_values, log)
    seen = values[np.isfinite(values)]
    if not len(seen):
        hint = ": pass log_scale=False" if log else ""
        raise ValueError(f"{metric} has no value that can be drawn{hint}")
    return values, seen


def _label(metric: str, labels: Mapping[str, str] | None) -> str:
    """The axis label of a metric; its log10 has the same one."""
    names = _NAMES | dict(labels or {})
    plain = metric.removeprefix("log10_")
    return names.get(metric, names.get(plain, plain))


def _thinned(values: np.ndarray) -> np.ndarray:
    """At most 5,000 values for a density, the extremes kept."""
    # shortcut: the shape is from a random sample; bin the values if it must be exact
    if len(values) <= 5_000:
        return values
    some = np.random.default_rng(0).choice(values, 5_000, replace=False)
    return np.concatenate([some, [values.min(), values.max()]])


def _long(samples: list[str]) -> float:
    """Extra inches that long sample names need."""
    return max(0, max(map(len, samples)) - 12) * 0.05


def _cutoffs(
    qc: bv.qc.CellQc, metric: str, log: bool
) -> tuple[dict[str, list[float]], list[float]]:
    """The cutoffs of every sample, and the hard ones for all, as drawn."""

    def drawn(values: list) -> list[float]:
        out = _scaled([v for v in values if v is not None], log)
        return out[np.isfinite(out)].tolist()

    own: dict[str, list[float]] = {}
    if qc.thresholds is not None:
        for row in qc.thresholds.filter(metric=metric).iter_rows(named=True):
            own[str(row["group"])] = drawn(
                [row["lower_threshold"], row["upper_threshold"]]
            )
    hard = (qc.hard_thresholds or {}).get(metric) or {}
    return own, drawn(list(hard.values()))


def _limits(seen: np.ndarray, cuts: list[float]) -> tuple[float, float]:
    """From the lowest to the highest of the values and the cutoffs.

    A lower cutoff below zero of values that never are is no cutoff: it is left out.
    """
    low = float(seen.min())
    real = [c for c in cuts if c >= 0 or low < 0]
    return min([low, *real]), max([float(seen.max()), *real])


def _above(
    ax: Axes,
    x: float,
    text: str,
    height: float,
    colour: str,
    ha,
    turn: int = 0,
    weight: str = "normal",
) -> None:
    ax.annotate(
        text, (x, 1), (0, height), ax.get_xaxis_transform(),
        "offset points", ha=ha, va="bottom", fontsize=5.5, color=colour,
        rotation=turn, annotation_clip=False, fontweight=weight,
    )  # fmt: skip


@atomic
@beartype
def density_plot(
    x: bv.qc.CellQc | Cells,
    grouping_column: str | None = None,
    variable: str | None = None,
    *,
    direction: Direction = "twosided",
    threshold: float | int = 3.0,
    log_scale: bool | None = None,
    metric_labels: Mapping[str, str] | None = None,
    colours: Mapping[str, str] | None = None,
) -> np.ndarray:
    """The density of a QC metric in every sample, with the cutoffs.

    One ridge per sample, each scaled to its own peak, with a white line at the
    median; a sample of fewer than ten cells has a line per cell instead, the
    median's taller. Red upright lines are the sample's cutoffs, red dashes under
    a ridge are its flagged cells and dashed lines are hard cutoffs. A sample whose
    median `bixverse` calls an outlier among the samples has its name in bold
    red. A density is of at most 5,000 cells drawn at random. A metric named
    `log10_...`, or shown on a log scale, gets ticks in counts.

    A CellQc brings the calls and cutoffs that were made with it. For a table
    `bixverse.qc.run_cell_qc` makes them here, on the scale that is drawn, and
    nothing is filtered by them.

    Args:
        x: `bixverse.qc.run_cell_qc` result, run with `groups` set to the
            sample. Or the object, or its `obs` table; an Enum sample column
            sets the order.
        grouping_column: Table only: the sample column.
        variable: The metric to draw. A CellQc defaults to all, side by side.
        direction: Table only: which tail(s) are flagged.
        threshold: Table only: MADs from the median.
        log_scale: Draw log10 of the values; a table is then called on it too, so
            a zero is below every cutoff. `None` does for a table, unless the
            column name starts with `log10`, and not for a CellQc.
        metric_labels: Metric name to axis label.
        colours: Colour per sample. Left out, all are one grey.

    Returns:
        The plot.

    Raises:
        ValueError: If `variable` is not a metric, a table comes without
            `grouping_column` and `variable`, `colours` misses a sample, the
            metric has no value that can be drawn, or a table on a log scale has
            a negative value or a sample that is half zeros.

    Examples:
        >>> density_plot(sc, "sample", "nnz", metric_labels={"nnz": "Genes per cell"})
    """
    qc, metrics, log, order = _calls(
        x, grouping_column, variable, direction, threshold, log_scale
    )
    names = pl.Series([str(g) for g in qc.groups])
    samples = order or _levels(names)
    of = _codes(names, samples)
    rows = {s: float(i) for i, s in enumerate(samples)}
    if colours is None:  # the names are on the rows: no colour to tell them by
        fill = dict.fromkeys(samples, "#aeb7bd")
    else:
        fill = dict(zip(samples, _fills(samples, colours), strict=True))
    step = max(0.14, min(0.32, 3.6 / len(samples)))  # inches per sample
    columns = min(len(metrics), 3)
    axes = _facets(
        len(metrics),
        min(3.5 + _long(samples), 7.2) if columns == 1 else 7.2 / columns,
        0.75 + step * (len(samples) + 0.8),
        columns,
    )
    for n, (ax, metric) in enumerate(zip(axes, metrics, strict=True)):
        values, seen = _values(qc.metrics[metric], metric, log)
        flagged = qc.final(metric)
        own, hard = _cutoffs(qc, metric, log)
        low, high = _limits(seen, [c for v in (*own.values(), hard) for c in v])
        pad = 0.04 * (high - low) or 1.0
        grid = np.linspace(low - pad, high + pad, 400)
        for i, (sample, y) in enumerate(rows.items()):
            base = y + 0.35
            here = values[(of == i) & np.isfinite(values)]
            if len(here):
                _ridge(ax, grid, here, base, fill[sample])
            if cuts := own.get(sample):
                ax.vlines(
                    cuts, base - 0.75, base + 0.12, color=UP, lw=0.9, zorder=y + 3
                )
            bad = values[(of == i) & flagged & np.isfinite(values)]
            ax.plot(
                bad, np.full(len(bad), base + 0.13), "|", color=UP, ms=2.6, mew=0.4,
                rasterized=True, zorder=y + 3,
            )  # fmt: skip
        for cut in hard:
            ax.axvline(cut, **_CUT)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(len(samples) - 0.4, -1.1)
        _open(ax, left=False)
        if colours is None:
            ax.set_yticks(list(rows.values()), list(rows))
            ax.tick_params(axis="y", length=0)
        else:
            _rail(ax, rows, fill)
        ax.tick_params(axis="y", labelleft=n % columns == 0)
        ax.set_xlabel(_label(metric, metric_labels))
        if log or metric.startswith("log10_"):
            _count_ticks(ax, "x")
        counts = {s: int((of == i).sum()) for i, s in enumerate(samples)}
        calls = {s: int(flagged[of == i].sum()) for i, s in enumerate(samples)}
        shown = {"Cells": counts} if n == 0 else {}
        _numbers(ax, rows, shown | {"Flagged": calls})
        for text in ax.texts[-len(samples) :]:  # the flagged column, as the dashes
            text.set_color(UP)
        _outlier_samples(ax, qc, metric)
    return axes


def _ridge(
    ax: Axes, grid: np.ndarray, values: np.ndarray, base: float, colour: str
) -> None:
    """One density on its baseline; a few cells or a single value are spikes."""
    y = base - 0.35
    median = float(np.median(values))
    if len(values) < _FEW or np.ptp(values) == 0:
        ax.vlines(values, base - 0.45, base, color=colour, lw=1, zorder=y + 2)
        ax.vlines(median, base - 0.75, base, color=colour, lw=1.5, zorder=y + 2)
        return
    kde = GaussianKDE(_thinned(values))
    near = (grid >= values.min()) & (grid <= values.max())
    at = np.concatenate([[values.min()], grid[near], [values.max()]])
    density = kde(at)
    scale = 1.1 / density.max()
    ax.fill_between(
        at, base - scale * density, base, facecolor=colour, edgecolor="white",
        linewidth=0.4, zorder=y + 1,
    )  # fmt: skip
    ax.vlines(
        median, base - scale * kde(median)[0], base, color="white", lw=0.8, zorder=y + 2
    )


def _outlier_samples(ax: Axes, qc: bv.qc.CellQc, metric: str) -> None:
    """Names in bold red for the samples that are outliers as a whole."""
    if qc.per_group_stats is None:
        return
    out = qc.per_group_stats.filter(metric=metric, is_outlier=True)["group"].to_list()
    if not out:
        return
    for label in ax.get_yticklabels():
        if label.get_text() in out:
            label.set(color=UP, fontweight="bold")
    if not ax.yaxis.get_tick_params()["labelleft"]:
        out_text = ", ".join(map(str, out))
        _note(ax, f"Outlier samples: {out_text}")
    else:
        _note(ax, "Bold red: median is an outlier among samples")


@atomic
@beartype
def joint_plot(
    x: bv.qc.CellQc | Cells,
    library_size: str | None = None,
    nb_features: str | None = None,
    *,
    cmap: Scale = "viridis",
    x_label: str | None = None,
    y_label: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Genes against counts per cell, both on a log scale.

    With a CellQc a hexagon in which most cells are flagged, by any of its
    metrics, is outlined in red, and the flagged cells are counted.

    Args:
        x: The object, its `obs` table, or a `bixverse.qc.run_cell_qc` result.
        library_size: The column or metric on the x axis, the counts per cell.
            Defaults to `lib_size`, for a CellQc `log10_lib_size`.
        nb_features: The column or metric on the y axis, the genes per cell.
            Defaults to `nnz`, for a CellQc `log10_nnz`. A CellQc metric named
            `log10_...` is shown in counts.
        cmap: Colour scale of the number of cells.
        x_label: x-axis label.
        y_label: y-axis label.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column is missing or a value is not positive.

    Examples:
        >>> joint_plot(sc)
    """
    is_qc = isinstance(x, bv.qc.CellQc)
    across = library_size or ("log10_lib_size" if is_qc else "lib_size")
    up = nb_features or ("log10_nnz" if is_qc else "nnz")
    if isinstance(x, bv.qc.CellQc):
        if missing := [c for c in (across, up) if c not in x.metrics]:
            raise ValueError(f"Not a metric: {missing}. There is {list(x.metrics)}")
        counts, genes = (
            10 ** np.asarray(x.metrics[c], dtype=float)
            if c.startswith("log10")
            else np.asarray(x.metrics[c], dtype=float)
            for c in (across, up)
        )
    else:
        obs = _obs(x, [across, up])
        counts, genes = obs[across].to_numpy(), obs[up].to_numpy()
    finite = np.isfinite(counts) & np.isfinite(genes)
    counts, genes = counts[finite], genes[finite]
    flagged = np.zeros(len(finite), bool)
    if isinstance(x, bv.qc.CellQc):
        flagged = np.any([x.final(m) for m in x.metrics], axis=0)[finite]
    if not (len(counts) and (counts > 0).all() and (genes > 0).all()):
        raise ValueError("A log scale needs positive values: drop the empty cells")
    if ax is None:
        ax = _new_axes(3.0, 2.6)
    grid: dict[str, Any] = {
        "gridsize": 50, "mincnt": 1, "xscale": "log", "yscale": "log",
    }  # fmt: skip
    bins = ax.hexbin(counts, genes, bins="log", cmap=cmap, linewidths=0.1, **grid)
    if flagged.any():  # before the ticks, which a second hexbin resets
        _flag_hexagons(ax, counts, genes, flagged, grid)
    _open(ax)
    for values, where, side in (
        (counts, (0, 1.02, 1, 0.14), "vertical"),
        (genes, (1.02, 0, 0.14, 1), "horizontal"),
    ):
        upright = side == "vertical"
        margin = ax.inset_axes(
            where, sharex=ax if upright else None, sharey=None if upright else ax
        )
        # widened, so that one cell or one value still has bins
        edges = np.geomspace(values.min() / 1.001, values.max() * 1.001, 50).tolist()
        margin.hist(values, edges, orientation=side, color="#aeb7bd")
        margin.axis("off")
    _count_ticks(ax, "x")
    _count_ticks(ax)
    ax.set_xlabel(x_label or _NAMES.get(across.removeprefix("log10_"), across))
    ax.set_ylabel(y_label or _NAMES.get(up.removeprefix("log10_"), up))
    where = (1.22, 0.3, 0.035, 0.4)
    _bar(ax, bins, "cells per\nhexagon", where, format=lambda n, _: f"{n:,.0f}")
    return ax


def _flag_hexagons(
    ax: Axes,
    counts: np.ndarray,
    genes: np.ndarray,
    flagged: np.ndarray,
    grid: Mapping[str, Any],
) -> None:
    """Red outlines where most cells are flagged, their key and their number."""
    marks = ax.hexbin(
        counts, genes, C=flagged.astype(float), reduce_C_function=np.mean,
        linewidths=0.6, **grid,
    )  # fmt: skip
    most = np.asarray(marks.get_array()) > 0.5
    marks.set_array(None)
    marks.set_facecolor("none")
    marks.set_edgecolor([UP if m else "none" for m in most])
    key = Line2D(
        [], [], marker="h", linestyle="", markersize=5, markerfacecolor="none",
        markeredgecolor=UP, markeredgewidth=0.8,
    )  # fmt: skip
    ax.legend(
        [key], ["most cells\nflagged"], loc="upper left", bbox_to_anchor=(1.22, 0.23),
        handlelength=0.8, handletextpad=0.4, borderpad=0, borderaxespad=0,
        fontsize=6,
    )  # fmt: skip
    ax.text(
        0.98, 0.02, f"{flagged.sum():,} of {len(flagged):,}\ncells flagged",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=GREY,
    )  # fmt: skip


@atomic
@beartype
def mito_plot(
    x: bv.qc.CellQc | Cells,
    grouping_column: str | None = None,
    variable: str = "mito",
    *,
    nb_features: str | None = None,
    threshold: float | int = 3.0,
    hard_threshold: float | int | None = None,
    cmap: Scale = "viridis",
    metric_labels: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Mitochondrial share against genes per cell, one panel per sample.

    Dying cells sit at the top left: few genes, and much of what is left is
    mitochondrial. The dashed line is the sample's upper cutoff, and the hexagons
    in which most cells are above it are red. The bars at the right count the
    cells along the share. The share is on a square root scale, which gives the
    low values, where most cells are, more room.

    Args:
        x: The object, its `obs` table, or a `bixverse.qc.run_cell_qc` result with
            the share and the genes per cell among its metrics.
        grouping_column: Table only: the sample column. An Enum sets the order.
        variable: The share, as `bixverse.qc.gene_set_proportions` writes it, from
            0 to 1, or a percentage. Values that never pass 1 are taken as shares.
        nb_features: The genes per cell. Defaults to `nnz`, for a CellQc
            `log10_nnz`.
        threshold: Table only: MADs above the median of a sample.
        hard_threshold: Table only: one cutoff for all samples in place of the
            MADs, on the scale of `variable`.
        cmap: Colour scale of the number of cells.
        metric_labels: Column or metric to axis label.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or metric is missing, or no cell has genes.

    Examples:
        >>> bv.qc.gene_set_proportions(sc, {"mito": mito_genes})
        >>> mito_plot(sc, "sample")
        >>> mito_plot(sc, "sample", hard_threshold=0.1)
    """
    if isinstance(x, bv.qc.CellQc):
        across = nb_features or "log10_nnz"
        if missing := [c for c in (variable, across) if c not in x.metrics]:
            raise ValueError(f"Not a metric: {missing}. There is {list(x.metrics)}")
        qc, order = x, []
        genes = np.asarray(x.metrics[across], dtype=float)
    else:
        if grouping_column is None:
            raise ValueError("A table needs `grouping_column`")
        across = nb_features or "nnz"
        obs = _finite(_obs(x, [grouping_column, variable, across]), variable)
        genes = obs[across].cast(pl.Float64).to_numpy()
        groups = obs[grouping_column]
        order = _levels(groups) if isinstance(groups.dtype, pl.Enum) else []
        hard = (
            None
            if hard_threshold is None
            else {variable: {"upper": float(hard_threshold)}}
        )
        qc = bv.qc.run_cell_qc(
            {variable: obs[variable].cast(pl.Float64).to_numpy()},
            np.arange(obs.height),
            groups=groups.cast(str).to_list(),
            directions={variable: "above"},
            threshold=float(threshold),
            hard_thresholds=hard,
            mad=hard is None,
        )
    if not across.startswith("log10"):
        genes = _scaled(genes, True)
    high = {None: ((qc.hard_thresholds or {}).get(variable) or {}).get("upper")}
    if qc.thresholds is not None:
        for row in qc.thresholds.filter(metric=variable).iter_rows(named=True):
            high[str(row["group"])] = row["upper_threshold"]
    high = {k: float(v) for k, v in high.items() if v is not None}
    share = np.asarray(qc.metrics[variable], dtype=float)
    seen = np.isfinite(genes) & np.isfinite(share)
    if not seen.any():
        raise ValueError("No cell has genes to draw on a log scale")
    percent = 100.0 if share[seen].max() <= 1 else 1.0
    if percent > 1 and (hard_threshold or 0) > 1:
        raise ValueError(f"`{variable}` goes from 0 to 1, so `hard_threshold` does too")
    share = np.sqrt(np.clip(percent * share, 0, None))
    of = np.array([str(g) for g in qc.groups])
    samples = [s for s in order or _levels(pl.Series(of)) if (seen & (of == s)).any()]
    most = max(
        [float(share[seen].max()), *(np.sqrt(percent * c) for c in high.values())]
    )
    top = 1.04 * most or 1.0
    left, right = genes[seen].min(), genes[seen].max()
    side = 0.04 * (right - left) or 0.1
    grid: dict[str, Any] = {
        "gridsize": 32, "extent": (left - side, right + side, 0, top), "mincnt": 1,
    }  # fmt: skip
    reds = LinearSegmentedColormap.from_list("above", ["#e9bcc0", UP, "#6f1f29"])
    columns = min(len(samples), 3)
    axes = _facets(len(samples), 1.85, 1.95, columns)
    layers = []
    for ax, sample in zip(axes, samples, strict=True):
        here = seen & (of == sample)
        cut = percent * min(high.get(s, np.inf) for s in (None, sample))
        above = share[here] > np.sqrt(cut)
        cells = (genes[here], share[here])
        bins = ax.hexbin(*cells, linewidths=0.1, **grid)
        mostly = ax.hexbin(*cells, C=above, reduce_C_function=np.mean, **grid)
        layers.append((bins, np.asarray(mostly.get_array()) > 0.5))
        mostly.remove()
        if np.isfinite(cut):
            ax.axhline(np.sqrt(cut), **_CUT)
            at = f"{cut:.2g}" if cut < 10 else f"{cut:.0f}"
            _subtitle(ax, f"{above.sum():,} of {here.sum():,} cells above {at}%")
        ax.set_xlim(left - side, right + side)
        ax.set_ylim(-0.03 * top, top)
        _open(ax)
        _count_ticks(ax, "x")
        if len(ax.get_xticks()) > 3:  # their names would touch
            tens = [m * 10**k for k in range(6) for m in (1, 3)]
            tens = [n for n in tens if left <= np.log10(n) <= right]
            if len(tens) > 3:
                tens = [n for n in tens if f"{n}"[0] == "1"]
            if len(tens) < 2:  # less than half a decade: every second tick
                tens = [round(10**t) for t in ax.get_xticks()[::2]]
            ax.set_xticks(np.log10(tens), [f"{n:,}" for n in tens])
        ticks = [t for t in (0, 1, 5, 10, 20, 40, 60, 80, 100) if np.sqrt(t) <= top]
        ticks = ticks if ticks[-1] >= 20 else [t for t in ticks if t != 1]
        if len(ticks) < 3:
            ticks = [t for t in MaxNLocator(4).tick_values(0, top**2) if t <= top**2]
        ax.set_yticks(np.sqrt(ticks), [f"{t:g}%" for t in ticks])
        ax.tick_params(axis="y", labelleft=ax in axes[::columns])
        margin = ax.inset_axes((1.02, 0, 0.13, 1), sharey=ax)
        edges = np.linspace(0, top, 45)
        for part, colour in ((~above, "#aeb7bd"), (above, UP)):
            margin.hist(
                share[here][part], edges, orientation="horizontal", color=colour
            )
        margin.axis("off")
        ax.set_title(textwrap.fill(sample, 22), loc="left", fontweight="bold", pad=12)
    most = max(float(np.max(bins.get_array())) for bins, _ in layers)
    norm = LogNorm(1, max(2, most))
    for bins, red in layers:
        counts = np.asarray(bins.get_array())
        bins.set_array(None)
        colours = np.where(
            red[:, None], reds(norm(counts)), colormaps[cmap](norm(counts))
        )
        bins.set(facecolor=colours, edgecolor=colours)
    figure = axes[0].figure
    _bar(
        axes[columns - 1], ScalarMappable(norm, cmap), "cells per\nhexagon",
        (1.24, 0.3, 0.05, 0.4), format=lambda n, _: f"{n:,.0f}",
    )  # fmt: skip
    names = {variable: "Mitochondrial share"} | dict(metric_labels or {})
    figure.supxlabel(_label(across, names), fontsize=7)
    figure.supylabel(_label(variable, names), fontsize=7)
    return axes
