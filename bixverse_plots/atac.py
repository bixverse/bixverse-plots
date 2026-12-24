"""The ATAC plots: fragment lengths, TSS profile, LSI depth and peak to gene links.

The numbers come from `bixverse.atac`.
"""

import textwrap
from collections.abc import Callable, Mapping
from typing import Literal, cast

import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.text import Annotation
from matplotlib.ticker import FuncFormatter, MaxNLocator

from bixverse_plots.labels import _boxed_labels
from bixverse_plots.look import (
    DOWN,
    GREY,
    HAIR,
    INK,
    PALE,
    UP,
    _fills,
    _levels,
    _open,
    _percent,
    _plottable,
    _subtitle,
)
from bixverse_plots.panels import _facets, _new_axes, atomic

# more lines than this on one axes cannot be told apart
_OVERLAID = 8
# where one, two and three nucleosomes begin, in bp
_NUCLEOSOMES = (147, 294, 441)


def _compact(count: float) -> str:
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if count >= 0.99995 * size:  # not 1000.0k
            return f"{count / size:.1f}{unit}"
    return f"{count:.0f}"


def _groups(
    frame: pl.DataFrame, x: str, y: str
) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    """Every group of the frame and its curve, rows with a gap left out."""
    column = frame["group"]
    if isinstance(column.dtype, pl.Enum):
        levels = _levels(column)
    else:  # as they come, like `bixverse.pl`
        levels = column.drop_nulls().unique(maintain_order=True).to_list()
    if not levels:
        raise ValueError(
            "No rows to draw: `bixverse.atac.fragment_profiles` gives one group "
            "per level of `group_by`, check what you filtered out"
        )
    curves = []
    for name in levels:
        part = frame.filter(pl.col("group").cast(pl.String) == name).sort(x)
        part = part.filter(pl.col(y).cast(pl.Float64).is_finite())
        curves.append((part[x].to_numpy(), part[y].to_numpy()))
    return levels, curves


def _fill(
    ax: Axes, x: np.ndarray, y: np.ndarray, colour: str, floor: float | None
) -> None:
    """The area under one curve, pale as the densities of the QC plots."""
    if floor is None:
        return
    ax.fill_between(x, floor, y, color=colour, alpha=0.3, linewidth=0, zorder=2)


def _overlay(
    ax: Axes | None,
    names: list[str],
    curves: list[tuple[np.ndarray, np.ndarray]],
    fill: list[str],
    notes: list[str],
    heading: str | None = None,
    floor: float | None = 0.0,
) -> Axes:
    """All groups on one axes, with a legend to the right if there are several."""
    labels = [textwrap.fill(n, 28) for n in names]
    if ax is None:
        extra = 0.0
        if len(names) > 1:
            longest = max(len(line) for label in labels for line in label.split("\n"))
            extra = 0.6 + 0.05 * longest
        ax = _new_axes(3.5 + extra, 2.2)
    for (x, y), label, note, colour in zip(curves, labels, notes, fill, strict=True):
        ax.plot(x, y, color=colour, linewidth=0.8, label=f"{label}  {note}")
        if len(names) == 1:
            _fill(ax, x, y, colour, floor)
    if len(names) > 1:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            title=heading,
            handlelength=1.2,
            alignment="left",
        )
    _open(ax)
    return ax


def _thinned(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and highest point of each of 200 stretches: all a panel shows."""
    if len(x) <= 400:
        return x, y
    stretches = np.array_split(np.arange(len(x)), 200)
    keep = np.unique([(s[np.argmin(y[s])], s[np.argmax(y[s])]) for s in stretches])
    return x[keep], y[keep]


def _multiples(
    names: list[str],
    curves: list[tuple[np.ndarray, np.ndarray]],
    fill: list[str],
    notes: list[str],
    mark: Callable[[Axes], None],
    floor: float | None = 0.0,
) -> np.ndarray:
    """One panel per group, the other groups pale behind it."""
    columns = 5
    axes = _facets(len(names), 1.4, 1.15, columns)
    # every panel repeats every curve, so the pale ones are thinned
    behind = [_thinned(x, y) for x, y in curves]
    for i, ax in enumerate(axes):
        for x, y in behind:
            ax.plot(x, y, color=PALE, linewidth=0.4, zorder=1)
        ax.plot(*curves[i], color=fill[i], linewidth=0.8, zorder=3)
        _fill(ax, *curves[i], fill[i], floor)
        mark(ax)
        ax.set_title(f"{textwrap.fill(names[i], 22)}\n{notes[i]}", fontsize=6)
        _open(ax)
        ax.tick_params(labelleft=i % columns == 0, labelbottom=i + columns >= len(axes))
    for ax in axes[1:]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])
    return axes


@atomic
@beartype
def fragment_length_plot(
    x: pl.DataFrame,
    *,
    log_scale: bool = False,
    colours: Mapping[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes | np.ndarray:
    """Fragment length distribution, one line per group.

    A good library peaks below 147 bp (nucleosome-free DNA, "free") and again
    near 200 and 400 bp (one and two nucleosomes, "mono" and "di"). Up to eight
    groups share the axes; more get a panel each. With one group, each region
    also says its share of all fragments, from its left edge up to, not
    including, its right edge.

    Args:
        x: The second frame of `bixverse.atac.fragment_profiles`.
        log_scale: log10 y axis.
        colours: Colour per group.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`. All groups go on it.

    Returns:
        The plot.

    Raises:
        ValueError: If a column is missing, `colours` misses a group or no group
            has a fragment.

    Examples:
        >>> tss, lengths = bv.atac.fragment_profiles(sc, fragments, gtf)
        >>> fragment_length_plot(lengths)
    """
    columns = ("group", "length", "fraction", "fragments")
    _plottable(x, columns, ("length",))
    percent = x.with_columns(pl.col("fraction") * 100)
    names, curves = _groups(percent, "length", "fraction")
    fill = _fills(names, colours)
    totals = dict(x.group_by(pl.col("group").cast(pl.String)).agg(
        pl.col("fragments").sum()
    ).iter_rows())  # fmt: skip
    if not any(totals.values()):
        raise ValueError(
            "No fragments in any group: do the cell ids match the barcodes of the file?"
        )
    notes = [_compact(totals[n]) for n in names]
    longest = int(x["length"].cast(pl.Int64).to_numpy().max())

    def mark(ax: Axes) -> None:
        ax.axvspan(*_NUCLEOSOMES[:2], color=PALE, alpha=0.45, linewidth=0, zorder=0)
        for at in _NUCLEOSOMES:
            ax.axvline(at, color=HAIR, linewidth=0.5, zorder=0)
        ax.set_xlim(0, longest)
        ax.xaxis.set_major_formatter("{x:,.0f}")
        if log_scale:
            ax.set_yscale("log")
            ax.minorticks_off()
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

    floor = None if log_scale else 0.0  # a log axis has no floor to fill from
    xlabel, ylabel = "Fragment length (bp)", "Fragments per bp (%)"
    if ax is None and len(names) > _OVERLAID:
        axes = _multiples(
            names, curves, fill, [f"{n} fragments" for n in notes], mark, floor
        )
        if not log_scale:
            axes[0].set_ylim(0)
        axes[0].figure.supxlabel(xlabel, fontsize=7)
        axes[0].figure.supylabel(ylabel, fontsize=7)
        return axes
    ax = _overlay(ax, names, curves, fill, notes, "Fragments", floor)
    mark(ax)
    top = max((float(y.max()) for _, y in curves if len(y)), default=1.0)
    if log_scale:
        ax.set_ylim(top=top * 6)  # room for the names of the regions
    else:
        ax.set_ylim(0, top * 1.3)
    edges = (0, *_NUCLEOSOMES)
    for name, left, right in zip(
        ("free", "mono", "di"), edges, edges[1:], strict=False
    ):
        if (middle := (left + right) / 2) < longest:
            if len(names) == 1:
                here = x.filter(pl.col("group").cast(pl.String) == names[0])
                inside = pl.col("length").is_between(left, right, closed="left")
                count = here.filter(inside)["fragments"].sum()
                name = f"{name}\n{_percent(count / totals[names[0]])}"
            ax.text(
                middle, 0.99, name, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=5.5, color=GREY,
            )  # fmt: skip
    if len(names) == 1:
        _subtitle(ax, f"{notes[0]} fragments")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


@atomic
@beartype
def tss_profile_plot(
    x: pl.DataFrame,
    *,
    value: Literal["enrichment", "insertions"] = "enrichment",
    colours: Mapping[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes | np.ndarray:
    """Tn5 insertions around the transcription start sites, one line per group.

    The peak printed is the highest enrichment of the drawn profile: the higher,
    the less background in the library. It is not the per cell
    `atac_tss_enrichment` of `bixverse.atac.fragment_qc`, so do not take QC
    cutoffs from it. Up to eight groups share the axes; more get a panel each.

    Args:
        x: The first frame of `bixverse.atac.fragment_profiles`.
        value: `"enrichment"` (over the flank background) or the raw
            `"insertions"`.
        colours: Colour per group.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`. All groups go on it.

    Returns:
        The plot.

    Raises:
        ValueError: If a column is missing or `colours` misses a group.

    Examples:
        >>> tss, lengths = bv.atac.fragment_profiles(sc, fragments, gtf)
        >>> tss_profile_plot(tss)
    """
    _plottable(x, ("group", "offset", value), ("offset",))
    names, curves = _groups(x, "offset", value)
    fill = _fills(names, colours)
    scored = value == "enrichment"
    notes = [
        (f"{y.max():.1f}" if len(y) else "n.d.") if scored else "" for _, y in curves
    ]
    half = int(x["offset"].cast(pl.Int64).abs().to_numpy().max())

    def mark(ax: Axes) -> None:
        ax.axvline(0, color=HAIR, linewidth=0.5, zorder=0)
        if scored:
            ax.axhline(1, color=HAIR, linewidth=0.5, zorder=0)
        ax.set_xlim(-half, half)
        ticks = [-half, -half // 2, 0, half // 2, half]
        labels = [
            "TSS" if t == 0 else f"{t / 1000:+g} kb".replace("-", "\N{MINUS SIGN}")
            for t in ticks
        ]
        ax.set_xticks(ticks, labels)

    floor = 1.0 if scored else 0.0  # enrichment counts from the background
    xlabel = "Distance from TSS"
    ylabel = "TSS enrichment" if scored else "Insertions"
    if ax is None and len(names) > _OVERLAID:
        if scored:
            notes = [f"peak {n}" for n in notes]
        axes = _multiples(names, curves, fill, notes, mark, floor)
        for one in axes:
            one.set_xticks([-half, 0, half], [f"\N{MINUS SIGN}{half / 1000:g} kb",
                           "TSS", f"+{half / 1000:g} kb"])  # fmt: skip
        axes[0].set_ylim(0)
        axes[0].figure.supxlabel(xlabel, fontsize=7)
        axes[0].figure.supylabel(ylabel, fontsize=7)
        return axes
    heading = "peak enrichment" if scored else None
    ax = _overlay(ax, names, curves, fill, notes, heading, floor)
    mark(ax)
    ax.set_ylim(0)
    if scored and len(names) == 1:
        ax.annotate(
            "background", (1, 1), xycoords=("axes fraction", "data"), xytext=(3, 0),
            textcoords="offset points", va="center", fontsize=5.5, color=GREY,
        )  # fmt: skip
    if scored and len(names) == 1 and len(curves[0][1]):
        offset, y = curves[0]
        peak = int(np.argmax(y))
        ax.plot(offset[peak], y[peak], "o", color=INK, markersize=2.5, zorder=4)
        ax.annotate(
            f"peak {y[peak]:.1f}",
            (offset[peak], y[peak]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=6,
            color=INK,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


@atomic
@beartype
def lsi_depth_plot(
    x: pl.DataFrame, *, threshold: float = 0.75, ax: Axes | None = None
) -> Axes:
    """Correlation of every LSI component with the sequencing depth.

    A component that tracks depth carries depth, not biology. Components beyond
    the cutoff are red; those left out of the embedding are hollow.

    Args:
        x: `bixverse.atac.get_lsi_depth_cor` result.
        threshold: Dashed lines at plus and minus this correlation.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If `component` or `depth_cor` is missing.

    Examples:
        >>> lsi_depth_plot(bv.atac.get_lsi_depth_cor(sc))
    """
    frame = _plottable(x, ("component", "depth_cor"), ("component", "depth_cor"))
    comp = frame["component"].to_numpy()
    cor = frame["depth_cor"].to_numpy()
    out = (
        frame["dropped"].to_numpy()
        if "dropped" in frame.columns
        else np.zeros(len(comp), dtype=bool)
    )
    if ax is None:
        ax = _new_axes(min(7.2, max(3.3, 1.0 + 0.07 * len(comp))), 2.2)
    colour = np.where(np.abs(cor) >= threshold, UP, GREY)
    ax.axhline(0, color=INK, linewidth=0.5, zorder=1)
    ax.vlines(comp, 0, cor, colors=colour.tolist(), linewidth=0.8, zorder=2)
    for hollow in (False, True):
        here = out == hollow
        ax.scatter(
            comp[here], cor[here], s=14, linewidths=0.9, zorder=3,
            facecolors="white" if hollow else colour[here].tolist(),
            edgecolors=colour[here].tolist(),
        )  # fmt: skip
    for at, text in ((threshold, f"cutoff {threshold:g}"), (-threshold, None)):
        ax.axhline(at, color=GREY, linewidth=0.5, linestyle=(0, (3, 2)), zorder=0)
        ax.annotate(
            text or f"\N{MINUS SIGN}{threshold:g}",
            (1, at),
            xycoords=("axes fraction", "data"),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=5.5,
            color=GREY,
        )
    if len(comp):
        i = int(np.argmax(np.abs(cor)))
        if abs(cor[i]) >= threshold or out[i]:
            right = comp[i] < 0.7 * comp.max()
            r = f"{cor[i]:.2f}".replace("-", "\N{MINUS SIGN}")
            # clear of the next stems that reach as high
            step, last = 1 if right else -1, i
            while (
                0 <= last + step < len(cor)
                and cor[last + step] * cor[i] > 0.5 * cor[i] ** 2
            ):
                last += step
            ax.annotate(
                f"component {comp[i]}\nr = {r}",
                # two lines of text have to stay inside the axes at r = 1
                (comp[last], float(np.clip(cor[i], -0.9, 0.9))),
                xytext=(6 if right else -6, 0),
                textcoords="offset points",
                ha="left" if right else "right",
                va="center",
                fontsize=6,
                color=INK,
                bbox={"fc": "white", "ec": "none", "pad": 0.5},  # off the cutoff
            )
    if out.any():
        keys = [
            ax.scatter(
                [], [], s=14, linewidths=0.9, facecolors=face, edgecolors=GREY,
                label=label,
            )
            for label, face in (("in the embedding", GREY), ("left out", "white"))
        ]  # fmt: skip
        ax.legend(
            handles=keys,
            loc="lower left",
            bbox_to_anchor=(0, 1),
            ncols=2,
            handletextpad=0.2,
            borderaxespad=0.2,
        )
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    last = comp.max() if len(comp) else 1
    ax.set_xlim(0, last + 1)
    ticks = MaxNLocator(integer=True, steps=[1, 2, 5, 10]).tick_values(0, last)
    ax.set_xticks([t for t in ticks if 0 < t <= last])  # there is no component 0
    ax.set_xlabel("LSI component")
    ax.set_ylabel("Correlation with depth (r)")
    _open(ax)
    ax.spines["bottom"].set_visible(False)
    return ax


@atomic
@beartype
def peak_to_gene_plot(
    links: pl.DataFrame,
    gene: str,
    *,
    fdr_threshold: float = 0.05,
    feature_labels: Mapping[str, str] | None = None,
    n_labels: int = 0,
    ax: Axes | None = None,
) -> Axes:
    """Which peaks around a gene go with its expression, and how far away.

    One stem per tested peak, its height the correlation of the peak with the
    gene. Linked peaks, those below the FDR threshold, are red above zero and
    blue below it; the others are light grey. `bixverse.atac.peak_to_gene` leaves
    those out by default, so give it `fdr=None` to see them.

    Args:
        links: `bixverse.atac.peak_to_gene` result.
        gene: A gene name or gene id of the table.
        fdr_threshold: Peaks with an FDR below this are linked.
        feature_labels: Gene id to the name shown. Genes left out keep their name.
        n_labels: Write the `peak_id` beside this many linked peaks, those with
            the lowest FDR. Ask for at most four, more do not fit.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column is missing (`peak_id` too with `n_labels`), the
            gene is not in the table, or its name stands for several gene ids.

    Examples:
        >>> links = bv.atac.peak_to_gene(mm, gtf, "leiden", fdr=None)
        >>> peak_to_gene_plot(links, "LYZ")
    """
    numbers = ("distance", "r", "fdr")
    named = ("peak_id",) if n_labels > 0 else ()
    frame = _plottable(links, ("gene_id", "gene_name", *named, *numbers), numbers)
    frame = frame.filter((pl.col("gene_id") == gene) | (pl.col("gene_name") == gene))
    if not frame.height:
        raise ValueError(f"Not in the links: {gene}")
    ids = frame["gene_id"].unique().sort().to_list()
    if len(ids) > 1:
        raise ValueError(f"Several genes are called {gene}, give one of: {ids}")
    name = (feature_labels or {}).get(ids[0], frame["gene_name"][0] or ids[0])
    frame = frame.with_columns(linked=pl.col("fdr") < fdr_threshold).sort(
        "linked", maintain_order=True
    )  # the linked ones on top
    kb = frame["distance"].to_numpy() / 1000
    r = frame["r"].to_numpy()
    linked = frame["linked"].to_numpy()
    colour = np.where(linked, np.where(r > 0, UP, DOWN), HAIR).tolist()
    ax = ax or _new_axes(4.6, 2.05)
    ax.axvline(0, color=HAIR, linewidth=0.5, zorder=0)
    ax.axhline(0, color=INK, linewidth=0.5, zorder=1)
    ax.vlines(kb, 0, r, colors=colour, linewidth=0.8, zorder=2)
    ax.scatter(kb, r, s=14, c=colour, linewidths=0, zorder=3, clip_on=False)
    ax.text(
        0, 1.02, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
        fontsize=6, fontstyle="italic", color=INK,
    )  # fmt: skip
    n, total = int(linked.sum()), len(linked)
    peaks = "peak" if n == 1 else "peaks"
    said = f"{n} linked {peaks}" if n == total else f"{n} of {total} peaks linked"
    _subtitle(ax, f"{said} at FDR < {fdr_threshold:g}")
    cast(Annotation, ax.texts[-1]).xyann = (0, 11)  # above the name of the gene
    low = min(1.05 * float(r.min()), -0.25)  # the lowest dot stays inside
    ax.set_ylim(low, 1)
    ax.set_xlabel("Distance of the peak from the TSS (kb)")
    ax.set_ylabel("Correlation with\nexpression (r)")
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\N{MINUS SIGN}"))
    )
    _open(ax)
    ax.spines["bottom"].set_visible(False)
    if n_labels > 0 and n:
        best = frame.with_row_index("row").filter("linked")
        best = best.sort("fdr", pl.col("r").abs(), descending=[False, True])
        _name_peaks(ax, kb, r, best.head(n_labels), low)
    return ax


def _name_peaks(
    ax: Axes, kb: np.ndarray, r: np.ndarray, best: pl.DataFrame, low: float
) -> None:
    """The names of the `best` peaks, off every stem and dot."""
    ticks = [t for t in ax.get_yticks() if low <= t <= 1]  # as without names
    ax.set_ylim(low, 1.2)  # room above the highest stem
    ax.set_yticks(ticks)
    rows = best["row"].to_numpy()
    along = np.linspace(0, 1, 100)
    texts = _boxed_labels(
        ax,
        kb[rows],
        r[rows],
        best["peak_id"].cast(pl.String).to_list(),
        [GREY] * len(rows),
        5.5,
        avoid_x=np.repeat(kb, len(along)),
        avoid_y=np.outer(r, along).ravel(),
    )
    for text in texts:  # plain names: the boxes are only for placing them
        text.set_bbox(None)
        text.set_color(INK)
