"""The shared look: colours by lineage, titles, notes and the cell type rail."""

import re
from collections.abc import Mapping, Sequence
from itertools import cycle, pairwise
from textwrap import fill
from typing import Any, Literal, cast

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath
from matplotlib.transforms import (
    Affine2D,
    Affine2DBase,
    ScaledTranslation,
    Transform,
    blended_transform_factory,
)

Cells = bv.SingleCells | bv.SingleCellsSubset | bv.MetaCells | pl.DataFrame
Lineages = Mapping[str, Sequence[str]]

INK, GREY, HAIR, PALE = "#26323a", "#6b757c", "#d5dadd", "#e4e8ea"
DOWN, UP = "#346b8a", "#b54c58"

# one family of shades per lineage, its main colour first
_FAMILIES = (
    ("#579cb5", "#34677f", "#8fb3b9", "#c2dde6"),  # teal
    ("#776da4", "#a39cc0", "#544b7a", "#c3bdd8"),  # plum
    ("#d78a32", "#ad682d", "#e0b979", "#7d5a35"),  # ochre
    ("#9b3339", "#c98f86", "#71353e", "#b9655f"),  # brick
    ("#5b8a66", "#a3bf9f", "#38593f", "#7fa67f"),  # sage
    ("#394a55", "#7b8690", "#aeb7bd", "#57656f"),  # slate
)

# Shades of the palette that stay apart from the red of flagged cells under protan
# and deutan sight (no brick, no sage or brown that turns into it), ordered so that
# neighbouring samples differ in grey.
_SAMPLES = [
    "#579cb5", "#776da4", "#d78a32", "#394a55", "#a39cc0", "#34677f", "#a3bf9f",
    "#ad682d", "#8fb3b9", "#544b7a", "#e0b979", "#365a79", "#aeb7bd", "#7b8690",
    "#c3bdd8", "#7fa67f",
]  # fmt: skip

# for expression and densities; signed values take DIVERGING
Scale = Literal["viridis", "cividis", "magma"]
# what the changes of a differential test are, which sets the words of a plot
Kind = Literal["genes", "activity"]

DIVERGING = LinearSegmentedColormap.from_list(
    "bixverse_diverging",
    ["#1d3f55", DOWN, "#a9c3cf", "#f4f5f5", "#e3b5b6", UP, "#6d1f2b"],
)


@beartype
def lineage_colours(lineages: Lineages) -> dict[str, str]:
    """One colour per cell type: the lineage sets the hue, the type the shade.

    The plots that take `lineages` call this themselves. Use it to give other
    figures the same colours.

    Args:
        lineages: Lineage name to its cell types.

    Returns:
        Cell type to hex colour, in the order given.

    Raises:
        ValueError: If a cell type is in two lineages, or there are more than
            six lineages.

    Examples:
        >>> lineage_colours(
        ...     lineages={
        ...         "T and NK": ["CD4 T", "NK"],
        ...         "Myeloid": ["DC"],
        ...     }
        ... )
        {'CD4 T': '#579cb5',
         'NK': '#34677f',
         'DC': '#d78a32'}
    """
    if len(lineages) > len(_FAMILIES):
        raise ValueError(f"At most {len(_FAMILIES)} lineages have their own hue")
    out: dict[str, str] = {}
    for types, family in zip(lineages.values(), _FAMILIES, strict=False):
        shades = list(family)
        if len(types) > len(shades):
            ramp = LinearSegmentedColormap.from_list("", sorted(family))
            shades = [to_hex(ramp(i / (len(types) - 1))) for i in range(len(types))]
        for cell_type, shade in zip(types, shades, strict=False):
            if cell_type in out:
                raise ValueError(f"In two lineages: {cell_type}")
            out[cell_type] = shade
    return out


@beartype
def sample_colours(samples: pl.Series) -> dict[str, str]:
    """One colour per sample, as in the quality control plots.

    Pass it as `colours` to a plot that has the samples in another place, such as
    an embedding.

    Args:
        samples: The sample of every cell, a column of obs. An Enum has its own
            order, text is sorted with s2 before s10.

    Returns:
        Sample to hex colour. From the seventeenth sample on they repeat.

    Examples:
        >>> obs = sc.obs(filtered=True)
        >>> colours = sample_colours(
        ...     samples=obs["sample"]
        ... )
        >>> embedding_plot(
        ...     sc,
        ...     embedding="umap",
        ...     colour_by="sample",
        ...     colours=colours,
        ... )
    """
    levels = _levels(samples)
    return dict(zip(levels, _fills(levels, None), strict=True))


def _fills(samples: list[str], colours: Mapping[str, str] | None) -> list[str]:
    if colours is not None:
        return _colours(samples, colours)
    return [c for c, _ in zip(cycle(_SAMPLES), samples, strict=False)]


def _palette(n: int) -> list[str]:
    """Colours without lineages: the main shade of every family, then the next."""
    colours = [family[i] for i in range(4) for family in _FAMILIES]
    return colours[:n] if n <= len(colours) else bv.pl.bx_colors("main", n=n)


def _levels(column: pl.Series) -> list[str]:
    """The values that occur: an Enum in its own order, in text s2 before s10."""
    values = column.drop_nulls().unique().sort().cast(pl.String).to_list()
    # an Enum that is only sorted, as bixverse makes them, has no order of its own
    text = isinstance(column.dtype, pl.Enum) and values == sorted(values)
    if text or column.dtype in (pl.String, pl.Categorical):
        values.sort(
            key=lambda v: [
                int(t) if t.isdecimal() else t for t in re.split(r"(\d+)", v)
            ]
        )
    return values


def _codes(column: pl.Series, levels: list[str]) -> np.ndarray:
    """The place of every value in `levels`, quicker to compare than text."""
    text = column.cast(pl.String)
    return text.replace_strict(
        levels, range(len(levels)), return_dtype=pl.Int64
    ).to_numpy()


def _colours(levels: list[str], colours: Mapping[str, str] | None) -> list[str]:
    if colours is None:
        return _palette(len(levels))
    if lost := [v for v in levels if v not in colours]:
        raise ValueError(f"No entry in `colours` for: {lost}")
    return [colours[v] for v in levels]


def _arrange(
    levels: list[str], lineages: Lineages | None, colours: Mapping[str, str] | None
) -> tuple[list[list[str]], dict[str, str]]:
    """The cell types in drawing order, by lineage, and their colours."""
    if lineages is None:
        return [levels], dict(zip(levels, _colours(levels, colours), strict=True))
    known = lineage_colours(lineages)
    if lost := [v for v in levels if v not in known]:
        raise ValueError(f"In no lineage: {lost}")
    blocks = [[t for t in types if t in levels] for types in lineages.values()]
    blocks = [b for b in blocks if b]
    order = [t for b in blocks for t in b]
    return blocks, dict(zip(order, _colours(order, colours or known), strict=True))


def _spread(blocks: list[list[str]]) -> dict[str, float]:
    """A row per cell type, with some air between lineages."""
    rows: dict[str, float] = {}
    for i, block in enumerate(blocks):
        for cell_type in block:
            rows[cell_type] = len(rows) + 0.55 * i
    return rows


def _obs(x: Cells, columns: list[str]) -> pl.DataFrame:
    """The obs columns of the kept cells, rows with a gap left out."""
    table = isinstance(x, pl.DataFrame)
    have = x.columns if table else x.obs_columns()
    if missing := [c for c in columns if c not in have]:
        raise ValueError(f"Columns not in obs: {missing}")
    frame = x if table else x.obs(cols=columns, filtered=True)
    return frame.select(columns).drop_nulls()


def _listed(genes: str | Sequence[str]) -> list[str]:
    """One gene or several, as a list."""
    return [genes] if isinstance(genes, str) else list(genes)


def _from_edge(ax: Axes, x: float) -> Transform:
    """x in points from an edge of the axes (0 left, 1 right), y in data."""
    points = (
        Affine2D().scale(1 / 72)
        + ax.figure.dpi_scale_trans
        + ScaledTranslation(x, 0, cast("Affine2DBase", ax.transAxes))
    )
    return blended_transform_factory(points, ax.transData)


def _rail(ax: Axes, rows: Mapping[str, float], colours: Mapping[str, str]) -> None:
    """Cell types on the left, each beside a strip of its colour."""
    ax.set_yticks(list(rows.values()), list(rows))
    ax.tick_params(axis="y", length=0, pad=9)
    for cell_type, y in rows.items():
        ax.add_patch(
            Rectangle(
                (-7, y - 0.5),
                3,
                1,
                transform=_from_edge(ax, 0),
                color=colours[cell_type],
                linewidth=0,
                clip_on=False,
            )
        )


def _hairlines(ax: Axes, blocks: list[list[str]], rows: Mapping[str, float]) -> None:
    """A thin line between lineages."""
    for above, below in pairwise(blocks):
        middle = (rows[above[-1]] + rows[below[0]]) / 2
        ax.axhline(middle, color=HAIR, linewidth=0.5, zorder=0)


def _numbers(
    ax: Axes, rows: Mapping[str, float], columns: Mapping[str, Mapping[str, int]]
) -> None:
    """Columns of counts to the right, lined up with the rows."""
    where = _from_edge(ax, 1)
    top = min(rows.values()) - 0.75
    for i, (name, values) in enumerate(columns.items(), 1):
        style: dict[str, Any] = {"transform": where, "ha": "right"}
        ax.text(
            28 * i,
            top,
            name,
            va="bottom",
            fontsize=5.5,
            fontweight="bold",
            color=GREY,
            **style,
        )
        for cell_type, y in rows.items():
            n = values[cell_type]
            shade = INK if n else "#aeb7bd"
            ax.text(28 * i, y, f"{n:,}", va="center", fontsize=6, color=shade, **style)


def _open(ax: Axes, left: bool = True) -> None:
    """Bottom axis line, and the left one if asked."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.minorticks_off()


def _limit(changes: pl.Series) -> float:
    """Where the colours of a fold change stop: the 95th percentile."""
    top = changes.abs().quantile(0.95)
    return float(top) if top else 1.0


def _bar(
    ax: Axes,
    points: ScalarMappable,
    title: str,
    where: tuple[float, float, float, float] = (1.02, 0.3, 0.025, 0.4),
    **kwargs: Any,
) -> Axes:
    """A slim colour bar to the right."""
    bar = ax.inset_axes(where)
    keys = ax.figure.colorbar(points, cax=bar, **kwargs)
    keys.outline.set_visible(False)
    keys.minorticks_off()
    bar.tick_params(labelsize=5.5, length=2)
    bar.set_title(title, fontsize=6, loc="left", pad=8)
    return bar


def _subtitle(ax: Axes, text: str) -> Axes:
    """Counts in grey, just above the axes."""
    ax.annotate(
        text,
        (0, 1),
        xytext=(0, 4),
        xycoords="axes fraction",
        textcoords="offset points",
        va="bottom",
        fontsize=6,
        color=GREY,
        annotation_clip=False,
    )
    return ax


def _note(ax: Axes, text: str) -> None:
    """A grey line under the axes that says how to read the plot."""
    ax.annotate(
        text,
        (0, 0),
        xycoords=("axes fraction", ax.xaxis.label),
        xytext=(0, -3),
        textcoords="offset points",
        va="top",
        fontsize=5.5,
        color=GREY,
        annotation_clip=False,
    )


def _sides(ax: Axes, groups: tuple[str, str]) -> None:
    """By the x axis title, the group that is higher on each side of zero.

    `groups` is the group higher on the left, then the one higher on the right.
    Set the x axis title first.
    """
    root = ax.get_figure(root=True)
    assert isinstance(root, Figure)
    root.canvas.draw()  # the room needs the final axes size
    title = ax.xaxis.label.get_window_extent().width / root.dpi
    half = ax.get_window_extent().width / root.dpi / 2 - 4 / 72  # less a little air
    room = half - title / 2  # on each side of the centred title
    y, va = 0.5, "center"
    left, right = (f"Higher in {g}" for g in groups)
    texts = [f"\u2190 {left}", f"{right} \u2192"]
    if _width(texts) > room:
        texts = [left, right]
    if _width(texts) > room:
        # under the title, which makes room for them so that a note stays below
        longest = max(len(left), len(right))
        fits = max(int(longest * half / _width([left, right])), 10)
        folded = [fill(t, fits).split("\n") for t in (left, right)]
        lines = max(map(len, folded))
        texts = ["\n".join(t + [""] * (lines - len(t))) for t in folded]
        y, va = 0, "bottom"
        ax.set_xlabel(ax.get_xlabel() + "\n" * lines)
    sides = zip((0, 1), ("left", "right"), (DOWN, UP), texts, strict=True)
    for x, ha, colour, text in sides:
        ax.annotate(
            text,
            (x, y),
            xycoords=("axes fraction", ax.xaxis.label),
            ha=ha,
            va=va,
            fontsize=6,
            color=colour,
            annotation_clip=False,
        )


def _titled(column: str, titles: Mapping[str, str] | None = None) -> str:
    """The name the reader sees: given, or the column name in words."""
    if titles and column in titles:
        return titles[column]
    words = column.replace("_", " ")
    # mixed case is a name of its own, and log is written small
    if not words.islower() or words.startswith("log"):
        return words
    return words[0].upper() + words[1:]


def _short(value: float, _at: int | None = None) -> str:
    """Two digits, or a whole number: never 1.2e+02. Also formats ticks."""
    text = f"{value:.2g}" if abs(value) < 99.5 else f"{value:,.0f}"
    return text.replace("-", "\N{MINUS SIGN}")


def _percent(share: float) -> str:
    """A share from 0 to 1 as text, that says none or all only when it is so."""
    if 0 < share < 0.01:
        return "<1%"
    if 0.99 < share < 1:
        return ">99%"
    return f"{100 * share:.0f}%"


@beartype
def _plottable(
    frame: pl.DataFrame, columns: tuple[str, ...], numbers: tuple[str, ...]
) -> pl.DataFrame:
    """The rows that can be drawn, or a `ValueError` naming a missing column."""
    if missing := [c for c in columns if c not in frame.columns]:
        raise ValueError(f"Columns not in frame: {missing}")
    return frame.filter(
        pl.all_horizontal(pl.col(c).cast(pl.Float64).is_finite() for c in numbers)
    )


@beartype
def _pick(
    names: pl.Series,
    fdr: np.ndarray,
    change: np.ndarray,
    significant: np.ndarray,
    n_label: int,
    highlight: str | Sequence[str] | None,
    column: str,
) -> np.ndarray:
    """Row numbers of the genes to label."""
    text = names.cast(pl.String)
    if highlight is not None:
        highlight = _listed(highlight)
        if missing := sorted(set(highlight) - set(text.drop_nulls())):
            raise ValueError(f"Not in `{column}`, or not plottable: {missing}")
        return np.flatnonzero(text.is_in(highlight).fill_null(False).to_numpy())
    rows = np.flatnonzero(significant & text.is_not_null().to_numpy())
    # by fdr, ties by the larger change
    rows = rows[np.lexsort((-np.abs(change[rows]), fdr[rows]))]
    down, up = rows[change[rows] <= 0], rows[change[rows] > 0]
    return np.concatenate([down[:n_label], up[:n_label]])


def _width(texts: Sequence[str]) -> float:
    """Inches of the widest of the texts at 6 pt, in the font in use."""
    font, measure = FontProperties(size=6), TextToPath()
    widths = (measure.get_text_width_height_descent(t, font, False)[0] for t in texts)
    return max(widths) / 72
