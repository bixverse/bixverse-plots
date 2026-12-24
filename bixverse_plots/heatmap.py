"""Heatmap of the top differential genes across samples, drawn with Marsilea.

Needs the extra: `pip install "bixverse-plots[heatmap]"`.
"""

import textwrap
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_hex
from matplotlib.figure import Figure, SubFigure
from matplotlib.font_manager import FontProperties
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from matplotlib.offsetbox import DrawingArea
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import Formatter

from bixverse_plots.de import _one_row_each
from bixverse_plots.look import (
    DIVERGING,
    DOWN,
    GREY,
    INK,
    UP,
    Kind,
    _levels,
    _pick,
    _plottable,
)
from bixverse_plots.panels import _new_figure, atomic
from bixverse_plots.trends import _symbols

if TYPE_CHECKING:
    import marsilea

_TREE = {"method": "average", "linewidth": 0.5, "size": 0.25}


def _marsilea():
    # importing marsilea rewrites the legend rcParams; rc_context puts them back
    with rc_context():
        import marsilea as ma
        import marsilea.plotter as mp
    return ma, mp


def _render(board: Any, figure: Figure | SubFigure) -> Any:
    # shortcut: marsilea's legends start on `plt.gca()`, which knows no figure made
    # without pyplot; drop this once legendkit takes the axes it is given.
    with patch.object(plt, "gca", figure.gca):
        return board.render(figure)


def _finish(build: Callable[..., Any], pad: float = 0.1) -> Any:
    """Render the board on the figure we are given, and return it.

    All its keys go in one column at the right, `pad` inches from the board.

    `build(wider, taller)` makes the board with its tiles that many inches larger.
    Marsilea places everything as fractions of its own size, so a figure of
    another size has to be met by the tiles, or the names are squeezed.
    """

    above = below = 0.0  # inches past the board, for keys taller than it

    def keyed(wider: float = 0, taller: float = 0):
        board = build(wider, taller)
        board.set_margin((0.03 + above, 0.03, 0.03 + below, 0.03))
        board.add_legends(stack_size=99, align_legends="left", box_padding=0, pad=pad)
        return board

    # marsilea lays the figure out itself, which constrained layout breaks
    with rc_context({"figure.constrained_layout.use": False}):
        scratch = Figure()
        FigureCanvasAgg(scratch)
        board = _render(keyed(), scratch)  # its size is known once it is drawn
        natural = scratch.get_size_inches()
        keys = board.layout.get_legend_ax().get_tightbbox()
        below = max(0.0, 0.03 - keys.y0 / scratch.dpi)
        above = max(0.0, keys.y1 / scratch.dpi + 0.03 - natural[1])
        natural[1] += above + below
        figure = _new_figure(*natural)
        root = figure.get_figure(root=True)
        assert root is not None
        spare = np.round(np.asarray(figure.bbox.size) / root.dpi - natural, 3)
        # the figure has the size asked for, which marsilea would set back
        with patch.object(figure, "set_size_inches", lambda *_: None, create=True):
            board = _render(keyed(*spare), figure)
            # names that turn upright on a narrower board make it taller than asked
            over = board.layout.get_figure_size()[1] - figure.bbox.height / root.dpi
            if over > 0.02:
                figure.clear()
                board = _render(keyed(spare[0], spare[1] - over), figure)
    for bar in root.findobj(DrawingArea):
        # the end numbers of a colour bar stay beside it, clear of its title
        if numbers := [t for t in bar.get_children() if isinstance(t, Text)]:
            numbers[0].set_verticalalignment("bottom")
            numbers[-1].set_verticalalignment("top")
    for strip in figure.findobj(QuadMesh):
        # as vectors, these many cells are a large file with white lines in between
        if np.size(strip.get_array()) > 100:
            strip.set_rasterized(True)
    if isinstance(figure, Figure):
        # without a placeholder, savefig "restores" the style's constrained layout
        figure.set_layout_engine(PlaceHolderLayoutEngine(True, True))
    return board


def _key(ticks: list[float], number: str | Formatter = "{x:g}") -> dict[str, Any]:
    """An upright colour bar, the same in every heatmap."""
    return {
        "ticks": ticks, "width": 0.7, "height": 4, "tick_width": 0, "format": number,
        "title_fontproperties": {"size": 6},
    }  # fmt: skip


def _greys(count: int) -> list[str]:
    """A grey per condition, light to dark: colours are for the tiles."""
    return [to_hex(c) for c in colormaps["Greys"](np.linspace(0.4, 0.85, count))]


@beartype
def _headers(
    levels: list[str], counts: list[int], target: float | None = None
) -> tuple[list[str], float, int]:
    """The block names, the width of the tiles in inches and the names' angle.

    A name too long for its block is wrapped, and the tiles widened to hold it.
    A block too small even for that turns every name upright. `target` is the
    width the tiles must have, for a figure of another size.
    """
    font = FontProperties(size=6)

    def points(text: str) -> float:
        return TextPath((0, 0), text, prop=font).get_extents().width + 8

    samples, most = sum(counts), 4.0  # wider than this leaves the page
    usual = min(max(1.2, 0.1 * samples), most)
    width = target or usual
    whole = [f"{v} (n = {n})" for v, n in zip(levels, counts, strict=True)]
    needed = max(
        points(name) / 72 * samples / n for name, n in zip(whole, counts, strict=True)
    )
    if needed <= (target or most / 2):
        return whole, max(width, needed), 0
    names, needed = [], width
    for level, n in zip(levels, counts, strict=True):
        name = f"{level} (n = {n})"
        if points(name) > 72 * width * n / samples:
            name = "\n".join([*textwrap.wrap(level, 12), f"(n = {n})"])
        names.append(name)
        widest = max(map(points, name.split("\n")))
        needed = max(needed, widest / 72 * samples / n)
    if needed <= max(most, width):
        return names, needed, 0
    return whole, width, 90


@atomic
@beartype
def deg_heatmap_plot(
    expression: pl.DataFrame,
    results: pl.DataFrame,
    group: str,
    *,
    label: str = "feature_id",
    log_fc: str = "log_fc",
    fdr: str = "fdr",
    fdr_threshold: float | int = 0.05,
    lfc_threshold: float | int = 1.0,
    n_genes: int = 10,
    highlight: str | Sequence[str] | None = None,
    feature_labels: Mapping[str, str] | None = None,
    id: str | None = None,
    level: str | None = None,
    kind: Kind = "genes",
) -> "marsilea.Heatmap":
    """The top up and down genes in every sample, as z-scores.

    Genes are picked as in `volcano_plot` and clustered. Samples are blocked by
    `group` and clustered inside each block. Beside each gene is its log fold
    change. Colours stop at two standard deviations. Nothing is tested or
    normalised here.

    Args:
        expression: One row per sample: the `group` column and one column per
            gene, already normalised and logged, for instance pseudobulk
            log CPM.
        results: One row per gene, as for `volcano_plot`.
        group: Column of `expression` with the condition. Enum levels set the
            order, otherwise first appearance does.
        label: Gene name column of `results`.
        log_fc: Log fold change column of `results`.
        fdr: Adjusted p value column of `results`.
        fdr_threshold: Significant genes are below this.
        lfc_threshold: Significant genes change at least this much either way.
        n_genes: How many significant genes to show each way.
        highlight: Show exactly these genes instead.
        feature_labels: Gene name to the name to print. Genes left out lose an
            Ensembl suffix, unless two genes would then share a name.
        id: Column of `expression` with the donor, for one sample per donor
            and condition. Inside each block the samples then stand in the
            order of the donors, 2 before 10, with their names below, instead
            of being clustered. In a figure too narrow for both, the gene tree
            is left out, as it is for `level`.
        level: Column of `results` to write beside each fold change, for
            instance `"log_cpm"`, the average expression that the z-score
            hides.
        kind: `"activity"` if the rows are activity scores of transcription
            factors or pathways, not genes: the plot then says score instead of
            fold change, and names are not in italics.

    Returns:
        The plot. Its `.ax` is the Marsilea board.

    Raises:
        ValueError: If a column or gene is missing or has missing values, no
            gene passes the cutoffs, a picked gene has two rows, there are fewer
            than two samples, or a donor has two samples in one condition.

    Examples:
        >>> deg_heatmap_plot(log_cpm, res, "condition").save("top_genes.pdf")
    """
    data = _plottable(results, (log_fc, fdr, label), (log_fc, fdr))
    change = data[log_fc].to_numpy().astype(float)
    adjusted = data[fdr].to_numpy().astype(float)
    significant = (adjusted < fdr_threshold) & (np.abs(change) >= lfc_threshold)
    rows = _pick(data[label], adjusted, change, significant, n_genes, highlight, label)
    if not len(rows):
        raise ValueError("No gene passes the cutoffs")
    genes = data[label].cast(pl.String).gather(rows.tolist()).to_list()
    _one_row_each(genes)

    needed = [group, *genes] + ([id] if id else [])
    if missing := [c for c in needed if c not in expression.columns]:
        raise ValueError(f"Columns not in expression: {missing}")
    if expression.height < 2:
        raise ValueError("A z-score needs at least two samples")
    samples = expression[group]
    values = expression.select(pl.col(genes).cast(pl.Float64)).to_numpy()
    finite = np.isfinite(values).all(axis=0)
    bad = [g for g, ok in zip(genes, finite, strict=True) if not ok]
    if bad or samples.null_count():
        raise ValueError(f"Missing or infinite values in: {bad or group}")
    # a gene that never changes is left at zero
    changes = np.ptp(values, axis=0) > 0
    spread = np.where(changes, values.std(axis=0, ddof=1), 1)
    scores = np.where(changes, (values - values.mean(axis=0)) / spread, 0)

    groups = samples.cast(pl.String).to_numpy()
    present = samples.cast(pl.String).unique(maintain_order=True).to_list()
    if isinstance(samples.dtype, pl.Enum):
        levels = samples.dtype.categories.to_list()
        present = [level for level in levels if level in present]
    greys = _greys(len(present))

    donors = None
    if id:
        column = expression[id]
        if column.null_count():
            raise ValueError(f"Missing values in: {id}")
        if expression.select(group, id).is_duplicated().any():
            raise ValueError(
                f"A `{id}` has two samples in one `{group}`: "
                f"pass one sample per `{id}` and `{group}`, or leave `id` out"
            )
        names, levels = column.cast(pl.String).to_list(), _levels(column)
        order = np.argsort([levels.index(n) for n in names], kind="stable")
        groups, scores, donors = groups[order], scores[order], np.array(names)[order]
    written: list[str] = []
    if level:
        if level not in results.columns:
            raise ValueError(f"Columns not in results: {[level]}")
        said = data[level].gather(rows.tolist()).cast(pl.Float64).to_numpy()
        if not np.isfinite(said).all():
            raise ValueError(f"Missing or infinite values in: {level}")
        written = [f"{v:.1f}".replace("-", "\N{MINUS SIGN}") for v in said]

    ma, mp = _marsilea()
    shown_as = _symbols(
        results[label].cast(pl.String).drop_nulls().to_list(), feature_labels
    )
    shown = [shown_as[g] for g in genes]
    counts = [int((groups == level).sum()) for level in present]
    named, width, turn = _headers(present, counts)
    height = max(1.2, 0.16 * len(genes))
    clipped = "\nclipped at ±2" if np.abs(scores).max() > 2 else ""

    fold = r"log$_2$ FC" if "log_cpm" in results.columns else "log FC"
    head_of_bars, style = (fold, "italic") if kind == "genes" else ("score", "normal")

    def build(wider: float = 0, taller: float = 0):
        header_names, tiles, angle = named, width, turn
        # never so narrow that a sample cannot be seen, or its donor read
        least = (0.075 if id else 0.05) * len(groups)
        tight = bool(id or level) and width + wider < least
        if wider:
            target = max(width + wider, least, 0.4)
            header_names, tiles, angle = _headers(present, counts, target)
        board = ma.Heatmap(
            scores.T,
            cmap=DIVERGING,
            vmin=-2,
            vmax=2,
            label=f"row z-score{clipped}",
            cbar_kws=_key([-2, 0, 2]),
            rasterized=True,
            width=tiles,  # inches
            height=max(height + taller, 0.09 * len(genes)),
        )
        board.set_margin(0.03)  # the default leaves 5 mm of white all round
        board.group_cols(groups, order=present, spacing=0.02)
        board.add_left(
            mp.Labels(shown, align="right", fontsize=6, fontstyle=style), pad=0.03
        )
        if len(genes) > 1:
            # the pad keeps the longest name off the tree
            board.add_dendrogram("left", **(_TREE | {"show": not tight}), pad=0.03)
        strip = mp.Colors(groups[None], palette=dict(zip(present, greys, strict=True)))
        board.add_top(strip, size=0.07, pad=0.03, legend=False)
        header = mp.Chunk(header_names, padding=3, fontsize=6, rotation=angle)
        board.add_top(header)
        if donors is None:
            # it orders the samples; add_meta=False, or it would reorder the
            # conditions
            board.add_dendrogram("bottom", add_meta=False, method="average", show=False)
        else:
            below = mp.Labels(donors, fontsize=5, color=INK, rotation=90)
            board.add_bottom(below, pad=0.03)
        small = {"fontsize": 5}
        board.add_right(
            mp.Numbers(
                change[rows],
                color=np.where(change[rows] > 0, UP, DOWN),
                fmt=lambda v: f"{v:.1f}".replace("-", "\N{MINUS SIGN}"),
                props=small,
                label=head_of_bars,
                label_loc="top",
                # marsilea would hand it the colour of the next heading
                label_props={"fontsize": 6, "rotation": 0, "color": "black"},
            ),
            name="fold",
            size=0.45,
            pad=0.3,  # room for the number that hangs left of a negative bar
        )
        if level:
            head = "mean\nlog$_2$ CPM" if level == "log_cpm" else level
            beside = mp.Labels(
                written,
                align="right",
                fontsize=5,
                color=GREY,
                label=head,
                label_loc="top",
                label_props={"fontsize": 6, "rotation": 0, "color": GREY},
            )
            board.add_right(beside, pad=0.2)
        return board

    # the pad keeps the colour bar past the longest fold change number
    board = _finish(build, pad=0.25)
    # every bar has its number, so the axis would say it twice
    bars = board.get_ax("fold")
    bars.xaxis.set_visible(False)
    bars.spines["bottom"].set_visible(False)
    return board
