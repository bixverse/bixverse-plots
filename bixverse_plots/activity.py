"""Activity scores of transcription factors or pathways, and the genes behind one.

The scores come from a linear model of the targets, done before; nothing is fitted
here. The heatmap needs the extra:
`pip install "bixverse-plots[heatmap]"`.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from bixverse_plots.de import _label_genes
from bixverse_plots.heatmap import _finish, _key, _marsilea
from bixverse_plots.look import (
    DIVERGING,
    DOWN,
    GREY,
    UP,
    _codes,
    _levels,
    _listed,
    _open,
    _pick,
    _plottable,
    _short,
)
from bixverse_plots.panels import _new_axes, atomic
from bixverse_plots.trends import _symbols

if TYPE_CHECKING:
    import marsilea


@atomic
@beartype
def activity_heatmap_plot(
    frame: pl.DataFrame,
    sources: str | Sequence[str] | None = None,
    *,
    n_sources: int = 20,
    source: str = "source",
    contrast: str = "obs",
    score: str = "es",
) -> "marsilea.Heatmap":
    """Activity scores, one row per transcription factor and one column per contrast.

    Red is a score above zero and blue one below, on a scale as long on both
    sides. The row with the highest mean of its scores is on top. A tile with a
    cross has no score, for instance because too few targets were measured. No
    p-value is shown: colour says how strong a score is, not how certain.

    Args:
        frame: A long table, one row per source and contrast.
        sources: The rows, top to bottom. Defaults to the `n_sources` with the
            largest score, up or down, in any contrast.
        n_sources: How many to show.
        source: Column with the transcription factor or pathway.
        contrast: Column with the contrast or cell type. An Enum sets the order.
        score: Column with the score.

    Returns:
        The plot. Its `.ax` is the Marsilea board.

    Raises:
        ValueError: If a column or source is missing, there are no scores, a source
            has more than one score in a contrast, `sources` is empty, or `n_sources`
            is below 1.

    Examples:
        >>> activity_heatmap_plot(scores, contrast="cell_type")
    """
    if n_sources < 1:
        raise ValueError("`n_sources` must be at least 1")
    data = _plottable(frame, (source, contrast, score), (score,))
    data = data.drop_nulls([source, contrast])
    if not data.height:
        raise ValueError("No scores to draw")
    if data.select(source, contrast).is_duplicated().any():
        raise ValueError(f"A `{source}` has more than one score in one `{contrast}`")
    contrasts = _levels(frame[contrast])  # also those without any score
    names = data[source].cast(pl.String)
    known = names.unique(maintain_order=True).to_list()
    table = np.full((len(known), len(contrasts)), np.nan)
    table[_codes(names, known), _codes(data[contrast], contrasts)] = data[score]
    if sources is None:
        strongest = np.argsort(-np.nanmax(np.abs(table), axis=1), kind="stable")
        picked = strongest[:n_sources]
        mean = np.nanmean(table[picked], axis=1)
        picked = picked[np.argsort(-mean, kind="stable")]
    else:
        wanted = _listed(sources)
        if not wanted:
            raise ValueError("`sources` is empty")
        if lost := [s for s in wanted if s not in set(known)]:
            raise ValueError(f"No score for: {lost}")
        picked = np.array([known.index(s) for s in wanted])
    rows, values = [known[i] for i in picked], table[picked]
    top = float(np.nanmax(np.abs(values))) or 1.0
    ma, mp = _marsilea()

    def build(wider: float = 0, taller: float = 0):
        board = ma.Heatmap(
            values, cmap=DIVERGING.with_extremes(bad="white"), vmin=-top, vmax=top,
            label="Activity score",
            cbar_kws=_key([-top, 0, top], FuncFormatter(_short)),
            rasterized=True, linewidth=0.5, linecolor="white",
            width=max(0.24 * len(contrasts) + wider, 0.3),
            height=max(0.16 * len(rows) + taller, 0.3),
        )  # fmt: skip
        board.set_margin(0.03)
        board.add_left(mp.Labels(rows, align="right", fontsize=6), pad=0.03)
        board.add_bottom(mp.Labels(contrasts, fontsize=6, rotation=90), pad=0.03)
        if (gaps := np.isnan(values)).any():
            cross = mp.MarkerMesh(gaps, color=GREY, marker="x", size=6, linewidth=0.5)
            board.add_layer(cross, legend=False)
            board.add_title(
                bottom="\N{MULTIPLICATION SIGN}: no score",
                fontsize=5.5,
                color=GREY,
                pad=0.03,
            )
        return board

    return _finish(build)


@atomic
@beartype
def activity_target_plot(
    frame: pl.DataFrame,
    *,
    target: str = "target",
    statistic: str = "z",
    weight: str = "weight",
    n_genes: int = 5,
    highlight: str | Sequence[str] | None = None,
    feature_labels: Mapping[str, str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """The genes behind one activity score: do many agree, or does one drive it?

    Every dot is a target of the transcription factor, a hollow triangle one that
    it represses. Its height is the change of
    the gene times its weight in the network, so a repressed target that falls
    fits an active factor. Targets are ranked by it. One dot far above the others
    means that the score rests on that gene.

    The colours compare a target with no change. A linear model compares it with all
    other genes, so where most genes went up, targets that rose a little less can fit
    here and still lower the score.

    Args:
        frame: The targets of one source, one row per gene. Rows without a
            statistic or weight are dropped.
        target: Column with the gene.
        statistic: Column with its change, the numbers the score was computed on.
        weight: Column with its weight in the network, negative for repression.
        n_genes: How many genes to name at each end.
        highlight: Name exactly these genes instead.
        feature_labels: Gene to the name to print. Genes left out lose an Ensembl
            suffix, unless two genes would then share a name.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or a highlighted gene is missing, there are no
            targets, a gene has two rows, or `n_genes` is below 0.

    Examples:
        >>> activity_target_plot(frame=targets.filter(source="STAT1")).title(
        ...     title="STAT1"
        ... )
    """
    if n_genes < 0:
        raise ValueError("`n_genes` must be 0 or more")
    columns = (target, statistic, weight)
    data = _plottable(frame, columns, columns[1:]).drop_nulls(target)
    if not data.height:
        raise ValueError("No targets to draw")
    if data[target].is_duplicated().any():
        raise ValueError(f"A `{target}` has two rows: pass the targets of one source")
    pull = pl.col(statistic).cast(pl.Float64) * pl.col(weight).cast(pl.Float64)
    data = data.with_columns(pull.alias("_pull"))
    data = data.sort("_pull", descending=True, maintain_order=True)
    ys = data["_pull"].to_numpy()
    xs = np.arange(1.0, len(ys) + 1)
    repressed = data[weight].to_numpy() < 0
    colours = np.select([ys > 0, ys < 0], [UP, DOWN], GREY).tolist()
    if ax is None:
        ax = _new_axes(3.5, 3.0)  # smaller, and names pile up at the ends
    ax.axhline(0, color=GREY, linewidth=0.5, zorder=0)
    sides = {"up": (ys > 0, UP), "down": (ys < 0, DOWN), "zero": (ys == 0, GREY)}
    for name, (here, colour) in sides.items():
        plain, turned = here & ~repressed, here & repressed
        ax.scatter(xs[plain], ys[plain], s=9, color=colour, linewidths=0, gid=name)
        # few, so hollow, larger and over the others
        ax.scatter(
            xs[turned], ys[turned], s=20, marker="v", facecolors="white",
            edgecolors=colour, linewidths=0.8, zorder=3.5, gid=f"repressed {name}",
        )  # fmt: skip
    dot: dict[str, Any] = {"linestyle": "", "markersize": 3.5, "marker": "o"}
    keys = [Line2D([], [], color=c, markeredgewidth=0, **dot) for c in (UP, DOWN)]
    names = [f"Supports activity ({(ys > 0).sum():,})"]
    names.append(f"Against ({(ys < 0).sum():,})")
    if repressed.any():
        hollow: dict[str, Any] = dot | {"marker": "v", "markerfacecolor": "white"}
        keys.append(Line2D([], [], color=GREY, markeredgewidth=0.8, **hollow))
        names.append(f"Repressed target ({repressed.sum():,})")
    for columns in (3, 2, 1):  # in as many rows as the width of the plot needs
        key = ax.legend(
            keys, names, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.2,
            ncols=columns, frameon=False, fontsize=6, handlelength=1,
            handletextpad=0.3, columnspacing=0.8, borderpad=0,
        )  # fmt: skip
        if key.get_window_extent().width <= ax.bbox.width:
            break
    key.set_gid("own")  # sides of genes, not colours that other plots share
    beside = 0.5 + 0.15 * len(ys)  # room for the names at both ends
    ax.set_xlim(1 - beside, len(ys) + beside)
    ax.margins(y=0.08)
    ranks = MaxNLocator(nbins=6, integer=True, min_n_ticks=1).tick_values(1, len(ys))
    ax.set_xticks([r for r in ranks if 1 <= r <= len(ys)])  # no ranks in the margins
    ax.yaxis.set_major_formatter(FuncFormatter(_short))
    ax.set_xlabel(f"{len(ys):,} targets, ranked" if len(ys) > 1 else "1 target")
    ax.set_ylabel(f"{statistic} \N{MULTIPLICATION SIGN} weight")
    _open(ax)
    picked = _pick(
        data[target],
        -np.abs(ys),
        ys,
        np.ones(len(ys), bool),
        n_genes,
        highlight,
        target,
    )
    shown = _symbols(data[target].cast(pl.String).to_list(), feature_labels)
    genes = data[target].cast(pl.String).gather(picked.tolist()).to_list()
    names = [shown[g] for g in genes]
    _label_genes(ax, names, xs, ys, colours, picked, 5, triangles=repressed)
    return ax
