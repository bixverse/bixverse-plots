"""Volcano plot of differential expression results."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator

from bixverse_plots.labels import _boxed_labels
from bixverse_plots.look import (
    DOWN,
    GREY,
    INK,
    UP,
    Kind,
    _pick,
    _plottable,
    _sides,
)
from bixverse_plots.panels import _new_axes, atomic
from bixverse_plots.trends import _symbols

_COLOURS = ("#cfcfca", DOWN, UP)  # not significant, down, up


@atomic
@beartype
def volcano_plot(
    frame: pl.DataFrame,
    *,
    label: str = "feature_id",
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
    ax: Axes | None = None,
) -> Axes:
    """Fold change against significance, with the top genes labelled.

    Blue genes are down and red ones up: they pass both cutoffs, which are the
    dashed lines. All others are grey. The legend counts the genes down and up,
    and the note under the axes gives the total and the fdr cutoff.

    The defaults fit `bixverse.de.run_edger_ql`. For `find_markers` use
    `log_fc="lfc", label="gene_id"`. Nothing is tested here.

    Each side of the x axis ends just past its own most extreme gene under
    `fdr_threshold`, with room for the names where genes are labelled. Genes
    further out are drawn as triangles on the edges, and genes with an fdr of
    zero as triangles at the top.

    Args:
        frame: One row per gene. Rows without a fold change or fdr are dropped.
        label: Gene name column.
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
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or a highlighted gene is missing.

    Examples:
        >>> res = bv.de.run_edger_ql(counts, design, genes, coef="stim")
        >>> ax = volcano_plot(res)
    """
    data = _plottable(frame, (log_fc, fdr, label), (log_fc, fdr))
    change = data[log_fc].to_numpy().astype(float)
    adjusted = data[fdr].to_numpy().astype(float)
    above = adjusted[adjusted > 0]
    floor = min(above.min(), fdr_threshold) if len(above) else 1e-300
    height = -np.log10(np.maximum(adjusted, floor))
    below = adjusted < fdr_threshold
    significant = below & (np.abs(change) >= lfc_threshold)
    classes = significant * (1 + (change > 0))

    low, high = _limits(change, below, max(lfc_threshold, 1))
    if (n_genes or highlight) and np.isfinite(high):
        # room for the boxes, so that no connector has to run through one
        room = 0.1 * (high - low)
        low, high = low - room, high + room
    shown = np.clip(change, low, high)
    if ax is None:
        ax = _new_axes(120 / 25.4, 105 / 25.4)
    off_scale, zero = shown != change, adjusted <= 0
    handles = _draw_classes(ax, shown, height, change, classes, off_scale, zero)
    if np.isfinite(high):
        ax.set_xlim(low, high)
    # the fdr line stays in view even when no gene reaches it
    if (tallest := max(height.max(initial=0), -np.log10(fdr_threshold))) > 0:
        ax.set_ylim(-0.03 * tallest, 1.12 * tallest)  # headroom for the names
    cut: dict[str, Any] = {"color": GREY, "lw": 0.5, "ls": (0, (4, 3))}
    ax.axhline(-np.log10(fdr_threshold), **cut)
    if lfc_threshold > 0:
        for edge in (-lfc_threshold, lfc_threshold):
            ax.axvline(edge, **cut)
    _frame(ax)
    # only an edgeR result (it has log_cpm) is known to be log2
    log = r"log$_2$" if "log_cpm" in frame.columns else "log"
    genes = kind == "genes"
    ax.set_xlabel(f"{log} fold change" if genes else "activity score")
    p_name = "FDR" if fdr == "fdr" else fdr
    ax.set_ylabel("\N{MINUS SIGN}log$_{10}$ " + p_name)

    total = f"total = {len(data):,} {'genes' if genes else 'scores'}"
    note = f"{total}, {p_name} < {fdr_threshold:g}"
    _volcano_texts(ax, handles, classes, note)
    if groups:
        _sides(ax, groups)

    picked = _pick(
        data[label], adjusted, change, significant, n_genes, highlight, label
    )
    colours = [_COLOURS[i] for i in classes]
    names = data[label].cast(pl.String).gather(picked.tolist()).to_list()
    shown_as = _symbols(
        frame[label].cast(pl.String).drop_nulls().to_list(), feature_labels
    )
    names = [shown_as.get(n, n) for n in names]
    _label_genes(
        ax, names, shown, height, colours, picked, label_size,
        italic=genes, triangles=off_scale | zero,
    )  # fmt: skip
    return ax


@beartype
def _limits(
    change: np.ndarray, below_fdr: np.ndarray, least: float | int
) -> tuple[float, float]:
    """The ends of the fold change axis.

    Each side stops just past its own most extreme gene under the fdr threshold,
    and no closer to zero than `least`, so that other genes cannot stretch it.
    """
    chosen = change[below_fdr]
    if not len(chosen):
        return -np.inf, np.inf
    return -1.08 * max(-chosen.min(), least), 1.08 * max(chosen.max(), least)


@beartype
def _draw_classes(
    ax: Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    change: np.ndarray,
    classes: np.ndarray,
    off_scale: np.ndarray,
    at_top: np.ndarray,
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
                rasterized=len(xs) > 10_000,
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
def _frame(ax: Axes) -> None:
    """Left and bottom edges only, without a grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, steps=[1, 2, 5, 10]))


@beartype
def _volcano_texts(
    ax: Axes, handles: list[PathCollection], classes: np.ndarray, note: str
) -> None:
    """Legend above the axes, the total and the cutoff below."""
    _, down, up = np.bincount(classes, minlength=3)
    key = ax.legend(
        handles[1:],
        [f"Down ({down:,})", f"Up ({up:,})"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=2,
        frameon=False,
        fontsize=7,
        markerscale=1.6,
        handlelength=1,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    key.set_gid("own")  # classes of genes, not colours that other plots share
    ax.annotate(
        note,
        (1, 0),
        xycoords=("axes fraction", ax.xaxis.label),
        xytext=(0, -1),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=6,
        color=GREY,
    )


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
) -> None:
    """Boxed gene names off the points, outlined in the colour of their point."""
    if not len(picked):
        return
    # a ring, or the point cannot be told from those around it; it would stick out
    # of a triangle, which is seen without one
    size_of = 9 if triangles is None else np.where(triangles[picked], 0, 9)
    ax.scatter(
        xs[picked], ys[picked], s=size_of, facecolors=[colours[i] for i in picked],
        edgecolors=INK, linewidths=0.6, zorder=3, rasterized=len(xs) > 10_000,
        gid="named",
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


@beartype
def _one_row_each(genes: list[str]) -> None:
    """A gene picked twice would otherwise fail deep inside polars."""
    if twice := sorted({g for g in genes if genes.count(g) > 1}):
        raise ValueError(f"`results` needs one row per gene; repeated: {twice}")
