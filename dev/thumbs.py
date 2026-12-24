"""Draw the small picture of every plot for the gallery, docs/img/thumb/*.svg.

Run with `uv run --all-extras python dev/thumbs.py`. A new plot needs a function
of its name here and a link in docs/index.md; the run stops when either is missing.

One language for all of them: a square of 96, no text, the colours of the plots.
The maps are the real cells of the documentation, one dot for the cells of a small
hexagon. The rest are sketches: they show the marks of a plot, not its data. Every
colour reads on white and on the dark page, so nothing here is black or near white.
"""
# ruff: noqa: B905  (a long list of colours is cut to the marks on purpose)

from collections.abc import Callable, Iterable
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

import bixverse as bv
import numpy as np
import polars as pl
from data import LINEAGES, kang, marrow
from matplotlib import colormaps
from matplotlib.colors import to_hex
from scipy.spatial import KDTree

import bixverse_plots as bp
from bixverse_plots.look import DIVERGING, GREY, UP, lineage_colours
from bixverse_plots.trajectories import _joined, _path, _smooth

DOCS = Path(__file__).parents[1] / "docs"
TEAL, PLUM, OCHRE, BRICK, SAGE = "#579cb5", "#776da4", "#d78a32", "#b9655f", "#5b8a66"
SLATE = "#7b8690"
MAIN = (TEAL, PLUM, OCHRE, BRICK)
FAINT = "#8a949b66"  # see-through, so pale on white and dim on dark
RNG = np.random.default_rng(1)
Points = Iterable[Any]  # pairs of numbers, NumPy's or not
DRAWINGS: dict[str, Callable[[], list[str]]] = {}


def drawing(draw: Callable[[], list[str]]) -> Callable[[], list[str]]:
    """Keep a drawing under its name, the name of the plot."""
    DRAWINGS[draw.__name__] = draw  # ty: ignore
    return draw


# marks


def _n(*values: Any) -> str:
    return " ".join(f"{v:.1f}".removesuffix(".0") for v in values)


def rect(x: float, y: float, w: float, h: float, fill: str, edge: str = "") -> str:
    line = f' stroke="{edge}" stroke-width="1.5"' if edge else ""
    size = f'width="{_n(w)}" height="{_n(h)}"'
    return f'<rect x="{_n(x)}" y="{_n(y)}" {size} fill="{fill}"{line}/>'


def line(points: Points, colour: str, width: float = 2, dash: str = "") -> str:
    way = "M" + "L".join(_n(*p) for p in points)
    style = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<path d="{way}" fill="none" stroke="{colour}" stroke-width="{width}"'
        f' stroke-linejoin="round" stroke-linecap="{"butt" if dash else "round"}"'
        f"{style}/>"
    )


def area(points: Points, colour: str) -> str:
    return f'<path d="M{"L".join(_n(*p) for p in points)}z" fill="{colour}"/>'


def dots(points: Points, colour: str, r: float = 2.2, edge: str = "") -> str:
    """Round ends of lines without length, the shortest way to write many dots."""
    way = "".join(f"M{_n(*p)}h0" for p in points)
    style = f'd="{way}" stroke-linecap="round" fill="none"'
    under = f'<path {style} stroke="{edge}" stroke-width="{2 * r + 2:g}"/>'
    top = f'<path {style} stroke="{colour}" stroke-width="{2 * r:g}"/>'
    return (under if edge else "") + top


def coloured(points: Points, colours: Iterable[str], r: float = 2.2) -> list[str]:
    groups: dict[str, list] = {}
    for p, c in zip(points, colours, strict=True):
        groups.setdefault(c, []).append(p)
    return [dots(ps, c, r) for c, ps in groups.items()]


def shade(values: np.ndarray, cmap: str = "viridis", low: float = 0.12) -> list[str]:
    """Values from 0 to 1 in eight steps, without the darkest end of the scale."""
    steps = np.round(np.clip(values, 0, 1) * 7) / 7
    return [to_hex(colormaps[cmap](low + (1 - low) * v)) for v in steps]


def signed(values: np.ndarray) -> list[str]:
    steps = np.round(np.clip(values, -1, 1) * 5) / 5
    return [to_hex(DIVERGING(0.5 + 0.42 * v)) for v in steps]


def tiles(
    colours: list[str], n: int, x: float, y: float, w: float, h: float, gap: float = 0
) -> list[str]:
    """A grid of `n` columns, row by row; one path for every colour."""
    rows = len(colours) // n
    dx, dy, groups = w / n, h / rows, {}
    for i, colour in enumerate(colours):
        corner = _n(x + i % n * dx, y + i // n * dy)
        # a hair wider without a gap, or the page shows between the tiles
        a, b = _n(dx - gap + 0.3 * (not gap)), _n(dy - gap + 0.3 * (not gap))
        groups[colour] = groups.get(colour, "") + f"M{corner}h{a}v{b}h-{a}z"
    return [f'<path d="{d}" fill="{c}"/>' for c, d in groups.items()]


def frame() -> str:
    return line([(10, 8), (10, 86), (88, 86)], GREY, 1.5)


def bump(x: np.ndarray, middle: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - middle) / width) ** 2)


def body(x: float, half: float, colour: str, sides: tuple = (-1, 1)) -> str:
    """A violin from top to bottom, or one half of it."""
    y = np.linspace(12, 82, 30)
    out = half * (bump(y, 58, 9) + 0.45 * bump(y, 34, 9))
    left, right = x + sides[0] * out, x + sides[1] * out
    return area([*zip(left, y), *zip(right[::-1], y[::-1])], colour)


# maps of real cells

SQUARE = (6, 6, 84)


@cache
def cells(name: str) -> pl.DataFrame:
    if name == "marrow":
        m = marrow()
        return _joined(m.fate, m.sc, "umap")
    k = kang()
    places = bv.pl.extract_embedding_data(k.sc, "umap", obs_cols=["cell_type"])
    gene = bv.pl.extract_gene_expression(k.sc, ["LYZ"], obs_cols=["cell_idx"])
    usage = bv.nmf.get_data(k.nmf).join(gene, on="cell_idx")
    changes = bv.pl.extract_milo_plot_data(k.sc, k.milo, embedding="umap", alpha=0.1)
    _, near = KDTree(changes.nodes["dim_1", "dim_2"]).query(places["dim_1", "dim_2"])
    return places.with_columns(change=changes.nodes["logFC"].to_numpy()[near]).join(
        usage, on="cell_id"
    )


def fitted(name: str, xy: np.ndarray, box: tuple[float, float, float]) -> np.ndarray:
    """Places on a map as places in a square: its left, top and side."""
    every = cells(name)["dim_1", "dim_2"].to_numpy()
    low, high = np.quantile(every, [0.002, 0.998], axis=0)
    middle = (xy - (low + high) / 2) * box[2] / (high - low).max()
    return middle * [1, -1] + [box[0] + box[2] / 2, box[1] + box[2] / 2]


@cache
def hexagons(
    name: str, step: float = 4.9, box: tuple = SQUARE, least: int = 5
) -> tuple[list, pl.DataFrame]:
    """The middle of every hexagon with cells, and what its cells have in common."""
    table = cells(name)
    grid = np.array(
        [
            (step * (i + j % 2 / 2), step * 0.866 * j)
            for i, j in product(range(-1, 30), range(-1, 30))
        ]
    )
    _, home = KDTree(grid).query(fitted(name, table["dim_1", "dim_2"].to_numpy(), box))
    numbers = [c for c, t in table.schema.items() if t.is_float()]
    ways = [pl.col(numbers).mean(), pl.len()]
    if "cell_type" in table.columns:
        ways.append(pl.col("cell_type").mode().sort().first())
    out = table.with_columns(home=home).group_by("home").agg(ways)
    out = out.filter(pl.col("len") >= least).sort("home")
    return [tuple(p) for p in grid[out["home"]]], out


def ranked(values: pl.Series) -> np.ndarray:
    """0 to 1, where 1 is the 95th percentile."""
    return (values / values.quantile(0.95)).to_numpy()


@drawing
def embedding_plot():
    spots, of = hexagons("kang")
    return coloured(spots, of["cell_type"].replace(lineage_colours(LINEAGES)))


@drawing
def feature_plot():
    spots, of = hexagons("kang")
    level = ranked(of["LYZ"])
    colours = [c if v > 0.2 else FAINT for c, v in zip(shade(level), level)]
    return coloured(spots, colours)


@drawing
def paga_plot():
    spots, _ = hexagons("kang")
    k = kang()
    graph = bv.pl.extract_paga_plot_data(k.sc, k.paga, embedding="umap", threshold=0.4)
    colours = lineage_colours(LINEAGES)
    out = [dots(spots, "#8a949b38")]
    for *ends, weight in graph.edges.select("x", "y", "xend", "yend", "weight").rows():
        way = fitted("kang", np.reshape(ends, (2, 2)), SQUARE)
        out.append(line(way, GREY, round(1 + 3 * weight, 1)))
    at = fitted("kang", graph.nodes["dim_1", "dim_2"].to_numpy(), SQUARE)
    sizes = np.sqrt(graph.nodes["n_cells"] / graph.nodes["n_cells"].max())
    for p, name, size in zip(at, graph.nodes["cluster"], sizes):
        out.append(dots([p], colours[name], round(3 + 4 * size, 1)))
    return out


@drawing
def milo_nhood_plot():
    spots, of = hexagons("kang")
    change = of["change"].to_numpy() / 3
    colours = [c if abs(v) > 0.25 else FAINT for c, v in zip(signed(change), change)]
    return coloured(spots, colours)


@drawing
def metacell_embedding_plot():
    spots, _ = hexagons("kang")
    big, of = hexagons("kang", 9.2, (9, 9, 78), 60)
    colours = of["cell_type"].replace(lineage_colours(LINEAGES))
    apart = [tuple(p + RNG.uniform(-1.3, 1.3, 2)) for p in big]
    out = [dots(spots, "#8a949b38")]
    few = (of["len"] < of["len"].median()).to_numpy()
    for some, r in ((few, 2.9), (~few, 3.9)):
        for c in sorted({*colours}):
            here = [p for p, s, d in zip(apart, some, colours) if s and c == d]
            out += [dots(here, c, r, GREY)] if here else []
    return out


@drawing
def trajectory_plot():
    spots, of = hexagons("marrow")
    table, fate = cells("marrow"), marrow().fate
    row = {c: i for i, c in enumerate(table["cell_id"])}
    xy = table["dim_1", "dim_2"].to_numpy()
    out = coloured(spots, shade(of["pseudotime"].to_numpy()))
    for branch, end in fate.terminal_states.items():
        way = _path(xy, table[branch].to_numpy(), row[fate.start_cell], row[end])
        way = [tuple(p) for p in fitted("marrow", _smooth(way, 6), SQUARE)[::3]]
        out += [line(way, "#ffffff", 5.5), line(way, BRICK, 2.8)]
    return out


# expression


@drawing
def dot_plot():
    share = (
        np.array(
            [
                [9, 7, 1, 1, 2],
                [5, 9, 1, 2, 1],
                [1, 2, 9, 1, 1],
                [1, 1, 2, 9, 6],
                [2, 1, 1, 5, 9],
            ]
        ).ravel()
        / 9
    )
    spots = [(26 + 14.5 * c, 14 + 16.5 * r) for r, c in product(range(5), range(5))]
    rail = [rect(8, 7 + 16.5 * r, 4, 15, c) for r, c in enumerate((*MAIN, SAGE))]
    each = zip(spots, shade(share), share)
    return [*rail, *(dots([p], c, 1.3 + 5 * s) for p, c, s in each)]


@drawing
def stacked_violin_plot():
    level = np.array([[9, 6, 1, 1], [2, 9, 2, 1], [1, 1, 9, 5], [2, 1, 3, 9]]) / 9
    out = []
    for (r, c), v in zip(product(range(4), range(4)), level.ravel().tolist()):
        x, floor = 21 + 19 * c, 24 + 20.5 * r
        at = np.linspace(-9, 9, 25)
        up = 15 * v * bump(at, 1.5, 3.4 if v > 0.4 else 5) + 1.6
        out.append(
            area([(x - 9, floor), *zip(x + at, floor - up), (x + 9, floor)], MAIN[r])
        )
    return out


@drawing
def heatmap_plot():
    rows = [
        [0.9, 0.7, -0.4, -0.6],
        [0.6, 1, -0.7, -0.3],
        [-0.6, -0.4, 1, 0.5],
        [-0.8, -0.5, 0.4, 1],
    ]
    values = RNG.normal(np.repeat(np.repeat(rows, 2, 0), 2, 1), 0.16)
    bars = [rect(8 + 20.2 * i, 8, 19.4, 5, c) for i, c in enumerate(MAIN)]
    return [*bars, *tiles(signed(values.ravel()), 8, 8, 16, 80, 72)]


@drawing
def feature_scatter_plot():
    grid = [
        (22 + 5.4 * (i + j % 2 / 2), 14 + 4.7 * j)
        for j, i in product(range(13), range(12))
    ]
    x, y = np.array(grid).T
    many = np.exp(
        -(((x - 60) / 16) ** 2 + ((y - 38) / 15) ** 2 + (x - 60) * (y - 38) / 300)
    )
    kept = many + RNG.uniform(-0.08, 0.08, len(x)) > 0.16
    inside = [p for p, k in zip(grid, kept) if k]
    edge = [(15, 80 - 5 * i) for i in range(10)] + [
        (26 + 5.4 * i, 80.5) for i in range(10)
    ]
    colours = shade(1.1 * many[kept]) + shade(np.tile(np.linspace(0.9, 0.1, 10), 2))
    return [frame(), *coloured(inside + edge, colours, 2.5)]


# differential expression


@drawing
def volcano_plot():
    change = np.r_[RNG.normal(0, 0.45, 80), RNG.uniform(-2.4, 2.5, 110)]
    high = 62 * (np.abs(change) / 2.5) ** 0.8 * RNG.uniform(0.4, 1.15, 190) + 2
    spots = list(zip(48 + 15 * change, 83 - np.minimum(high, 68)))
    colours = [
        FAINT if abs(c) < 0.75 or h < 9 else UP if c > 0 else "#4d86a5"
        for c, h in zip(change, high)
    ]
    cut = [line([(x, 8), (x, 86)], GREY, 1, "3 3") for x in (36.5, 59.5)]
    return [*cut, line([(8, 86), (88, 86)], GREY, 1.5), *coloured(spots, colours, 1.9)]


@drawing
def deg_heatmap_plot():
    sign = np.repeat([1, 1, 1, 1, -1, -1, -1], 6).reshape(7, 6)
    side = np.repeat([[-1, -1, -1, 1, 1, 1]], 7, 0)
    values = (sign * side * 0.65 + RNG.normal(0, 0.17, (7, 6))).reshape(7, 6)
    out = [rect(8, 8, 26, 5, FAINT), rect(36, 8, 26, 5, GREY)]
    out += tiles(signed(values[:, :3].ravel()), 3, 8, 16, 26, 72)
    out += tiles(signed(values[:, 3:].ravel()), 3, 36, 16, 26, 72)
    for r, w in enumerate((15, 12, 9, 6, -5, -8, -10)):
        x = 73 if w > 0 else 73 + w
        out.append(
            rect(x + 1, 17.5 + 72 / 7 * r, abs(w), 7.5, UP if w > 0 else "#4d86a5")
        )
    return out


# transcription factors


@drawing
def bar_plot():
    out = [line([(38, 8), (38, 88)], GREY, 1.5)]
    for i, w in enumerate((50, 41, 27, 18, 11, -8, -15, -25)):
        colour = UP if w > 0 else "#4d86a5"
        out.append(rect(min(38, 38 + w), 10 + 9.8 * i, abs(w), 7, colour))
    return out


@drawing
def activity_heatmap_plot():
    own = np.random.default_rng(3)  # RNG would redraw every plot after this one
    level = np.linspace(1, -0.75, 7)[:, None] * own.uniform(0.6, 1.1, (7, 6))
    level[:, 4] *= 0.2
    return tiles(signed(level.ravel()), 6, 10, 8, 76, 80, 1.5)


@drawing
def activity_target_plot():
    x = np.linspace(0, 1, 26)
    y = 52 - 42 * np.exp(-7 * x) + 26 * np.exp(-9 * (1 - x))
    spots = list(zip(14 + 72 * x, y))
    colours = [UP if v < 52 else "#4d86a5" for v in y]
    zero = line([(10, 52), (88, 52)], GREY, 1, "3 3")
    return [frame(), zero, *coloured(spots, colours, 2.6)]


# abundance


@drawing
def abundance_plot():
    out = [line([(18, 87), (88, 87)], GREY, 1.5)]
    ends = zip(range(5), (80, 58, 52, 68, 34), (TEAL, TEAL, PLUM, OCHRE, BRICK))
    for i, x, colour in ends:
        y = 14 + 15.5 * i
        out += [rect(9, y - 6.5, 4, 13, colour), line([(18, y), (x, y)], FAINT, 2)]
        out.append(dots([(x, y)], colour, 5))
    return out


@drawing
def composition_plot():
    shares = [
        (30, 12, 26, 12),
        (24, 16, 34, 6),
        (36, 9, 22, 13),
        (18, 22, 30, 10),
        (32, 8, 36, 4),
    ]
    out = []
    for i, bar in enumerate(shares):
        top = 88.0
        for share, colour in zip(bar, MAIN):
            top -= share
            out.append(rect(8 + 16.4 * i, top, 14, share + 0.3, colour))
    return out


@drawing
def milo_violin_plot():
    out = [line([(48, 6), (48, 88)], GREY, 1.2, "3 3")]
    for row, (spread, middle) in enumerate(((15, 5), (11, -3), (16, -7), (6, 3))):
        y0, spots = 17 + 20.5 * row, []
        for x in np.arange(10, 89, 3.7):
            tall = round(3.4 * np.exp(-0.5 * ((x - 48 - middle) / spread) ** 2))
            spots += [(x, y0 + 3.7 * j) for j in range(-tall + 1, tall) if tall]
        change = (np.array([x for x, _ in spots]) - 48) / 26
        colours = [c if abs(v) > 0.3 else FAINT for c, v in zip(signed(change), change)]
        out += coloured(spots, colours, 1.7)
    return out


# distributions


@drawing
def violin_plot():
    out = []
    for x, colour in zip((20, 48, 76), MAIN):
        out += [body(x, 13, colour), rect(x - 1.5, 38, 3, 28, "#26323a")]
        out.append(dots([(x, 55)], "#ffffff", 2.4))
    return out


def box(
    x: float,
    half: float,
    top: float,
    bottom: float,
    middle: float,
    fill: str,
    edge: str,
) -> list[str]:
    return [
        line([(x, top - 16), (x, bottom + 13)], edge, 1.5),
        rect(x - half, top, 2 * half, bottom - top, fill, edge),
        line([(x - half, middle), (x + half, middle)], edge, 2.4),
    ]


@drawing
def box_plot():
    out = []
    for x, shift, colour in zip((20, 48, 76), (0, -10, 7), MAIN):
        out += box(x, 9.5, 34 + shift, 62 + shift, 50 + shift, colour + "59", colour)
        out.append(
            dots(
                [(x, 11 + shift), (x, 81 + shift)][shift < 0 : 2 - (shift > 0)],
                colour,
                1.7,
            )
        )
    return out


@drawing
def violin_box_plot():
    out = []
    for x, colour in zip((20, 48, 76), MAIN):
        out += [
            body(x, 13, colour + "b0"),
            *box(x, 4.2, 40, 66, 55, "#ffffff", "#4c5860"),
        ]
    return out


@drawing
def raincloud_plot():
    out = []
    for x, colour in zip((21, 50, 79), MAIN):
        y = np.r_[RNG.normal(58, 8, 13), RNG.normal(35, 7, 6)]
        side = RNG.uniform(5.5, 11, len(y))
        out += [body(x, 14, colour, (-1, 0)), dots(zip(x + side, y), colour, 1.3)]
        out += [rect(x - 0.4, 45, 3.8, 21, "#ffffff", GREY)]
    return out


# quality control


@drawing
def density_plot():
    out, x = [], np.linspace(18, 88, 40)
    for i, colour in enumerate(MAIN):
        floor = 26 + 19.5 * i
        up = 17 * bump(x, 46 + 2 * i, 7.5) + 7 * bump(x, 67, 7)
        out += [area([(18, floor), *zip(x, floor - up), (88, floor)], colour)]
        out += [rect(9, floor - 15, 4, 15, colour)]
        out += [line([(p, floor - 9), (p, floor)], UP, 1.8) for p in (24, 82)]
    return out


def cloud(where: np.ndarray, tilt: float, wide: tuple[float, float]) -> list[str]:
    """Hexagons that thin out from the middle."""
    grid = np.array(
        [(4.9 * (i + j % 2 / 2), 4.25 * j) for i, j in product(range(20), range(22))]
    )
    x, y = (grid - where).T
    many = np.exp(-((x / wide[0]) ** 2) - ((y + tilt * x) / wide[1]) ** 2)
    kept = many > 0.13
    return coloured([tuple(p) for p in grid[kept]], shade(1.1 * many[kept]), 2.3)


@drawing
def joint_plot():
    x = np.linspace(12, 74, 30)
    y = np.linspace(26, 84, 30)
    top = area([(12, 20), *zip(x, 20 - 13 * bump(x, 42, 11)), (74, 20)], FAINT)
    side = area([(77, 26), *zip(77 + 13 * bump(y, 55, 9), y), (77, 84)], FAINT)
    axis = line([(10, 24), (10, 86), (74, 86)], GREY, 1.5)
    return [axis, top, side, *cloud(np.array([42, 55]), 0.75, (19, 7.5))]


@drawing
def mito_plot():
    spots = [
        (26, 16),
        (35, 28),
        (22, 33),
        (44, 22),
        (31, 38),
        (52, 35),
        (41, 38),
        (18, 22),
    ]
    cut = line([(12, 45), (88, 45)], UP, 1.5, "4 3")
    return [frame(), cut, dots(spots, UP, 2.5), *cloud(np.array([57, 66]), 0, (17, 9))]


# variable genes and PCA


@drawing
def hvg_plot():
    x = RNG.uniform(14, 86, 130)
    y = 74 - 9 * bump(x, 52, 18) + RNG.normal(0, 3.2, 130)
    high = RNG.uniform(18, 84, 34)
    up = 60 - 9 * bump(high, 52, 18) - RNG.exponential(13, 34)
    found = [(a, b) for a, b in zip(high, up) if b > 9]
    return [frame(), dots(zip(x, y), FAINT, 1.8), dots(found, TEAL, 2.1)]


# ATAC


@drawing
def fragment_length_plot():
    x = np.linspace(10, 88, 90)
    ripple = 1 + 0.13 * np.sin(x * 2.1)
    y = 66 * bump(x, 21, 4.5) * ripple + 34 * bump(x, 42, 5) + 13 * bump(x, 62, 6) + 2
    way = list(zip(x, 86 - y))
    shape = area([(10, 86), *way, (88, 86)], TEAL + "59")
    parts = [line([(p, 8), (p, 86)], FAINT, 1.5) for p in (32, 53)]
    return [*parts, shape, line(way, TEAL, 2), frame()]


@drawing
def lsi_depth_plot():
    out = [line([(8, 50), (88, 50)], GREY, 1.5)]
    out += [line([(8, y), (88, y)], GREY, 1.2, "3 3") for y in (22, 78)]
    ends = (12, 41, 58, 44, 63, 46, 54, 47, 52)
    for i, y in enumerate(ends):
        x, colour = 14 + 8.8 * i, SLATE if i else UP
        out += [line([(x, 50), (x, y)], colour, 2), dots([(x, y)], colour, 3.2)]
    return out


@drawing
def tss_profile_plot():
    x = np.linspace(8, 88, 81)
    y = 66 * np.exp(-np.abs(x - 48) / 7) + 7 * bump(x, 60, 3) + 10 * bump(x, 48, 20) + 3
    way = list(zip(x, 86 - y))
    shape = area([(8, 86), *way, (88, 86)], TEAL + "59")
    return [shape, line(way, TEAL, 2.2), line([(8, 86), (88, 86)], GREY, 1.5)]


@drawing
def peak_to_gene_plot():
    out = [
        line([(8, 56), (88, 56)], GREY, 1.5),
        line([(48, 8), (48, 88)], GREY, 1.2, "3 3"),
    ]
    peaks = {
        13: 34,
        24: 68,
        33: 50,
        41: 22,
        46: 12,
        52: 28,
        57: 74,
        66: 61,
        74: 38,
        84: 80,
    }
    for x, y in peaks.items():
        colour = FAINT if abs(y - 56) < 9 else UP if y < 56 else "#4d86a5"
        out += [line([(x, 56), (x, y)], colour, 2), dots([(x, y)], colour, 3)]
    return out


# trajectories


@drawing
def flow_plot():
    ways = [
        (8, 8, 26, TEAL), (34, 48, 9, TEAL), (47, 34, 11, PLUM), (62, 61, 22, OCHRE),
        (43, 87, 3, BRICK),
    ]  # fmt: skip
    out = []
    for a, b, h, colour in ways:
        d = f"M16 {a}C48 {a} 48 {b} 80 {b}v{h}C48 {b + h} 48 {a + h} 16 {a + h}z"
        out.append(f'<path d="{d}" fill="{colour}73"/>')
        out += [rect(9, a, 6, h, SLATE), rect(81, b, 6, h, colour)]
    return out


@drawing
def gene_trend_plot():
    x = np.linspace(12, 84, 30)
    t = (x - 12) / 72
    curves = [
        (TEAL, 76 - 58 / (1 + np.exp(-(t - 0.45) * 11)), ""),
        (PLUM, 66 - 26 * bump(t, 0.45, 0.2), "5 3"),
        (OCHRE, 26 + 48 / (1 + np.exp(-(t - 0.4) * 9)), ""),
    ]
    out = [frame()]
    for colour, y, dash in curves:
        out += [line(zip(x, y), colour, 2.6, dash), dots([(x[-1], y[-1])], colour, 3.4)]
    return out


@drawing
def gene_trend_heatmap_plot():
    t = np.linspace(0, 1, 12)
    rows = [np.tanh((t - turn) * 7) for turn in np.linspace(0.05, 0.95, 9)]
    bar = tiles(shade(t), 12, 16, 8, 72, 5)
    rail = [rect(8, 16 + 24 * i, 5, 23.3, c) for i, c in enumerate(MAIN[:3])]
    return [*bar, *rail, *tiles(signed(0.9 * np.concatenate(rows)), 12, 16, 16, 72, 72)]


# gene programmes


@drawing
def program_plot():
    out = [line([(10, 8), (10, 88)], GREY, 1.5)]
    for i, x in enumerate((84, 74, 62, 57, 46, 41, 36)):
        y = 14 + 11.2 * i
        out += [line([(12, y), (x - 4, y)], FAINT, 1.8)]
        out.append(dots([(x, y)], "#ffffff" if i in (1, 4) else SLATE, 2.6, GREY))
    return out


@drawing
def nmf_usage_plot():
    out: list[str] = []
    lead = ((TEAL, PLUM, OCHRE), (OCHRE, TEAL, PLUM), (PLUM, OCHRE, TEAL))
    for block, colours in enumerate(lead):
        first = np.sort(RNG.uniform(22, 70, 8))[::-1]
        second = (80 - first) * RNG.uniform(0.35, 0.75, 8)
        x0 = 8 + 27.3 * block
        parts = np.stack([first, second, 80 - first - second])
        floor = (88 - np.cumsum(parts, 0)).tolist()
        for colour, tops, tall in zip(colours, floor, parts.tolist()):
            d = "".join(
                f"M{_n(x0 + 3.15 * j, y)}h3.3v{_n(h + 0.3)}h-3.3z"
                for j, (y, h) in enumerate(zip(tops, tall))
            )
            out.append(f'<path d="{d}" fill="{colour}"/>')
    return out


@drawing
def program_heatmap_plot():
    level = np.repeat(np.eye(5), 2, 1) * 0.75 + RNG.uniform(0, 0.28, (5, 10))
    bars = [rect(8 + 16 * i, 8, 15.2, 5, c) for i, c in enumerate((*MAIN, SAGE))]
    return [*bars, *tiles(shade(1 - level.ravel(), "magma", 0.2), 10, 8, 16, 80, 72)]


@drawing
def program_similarity_plot():
    home = np.repeat([0, 1, 2, 3], [3, 4, 2, 3])
    noise = RNG.uniform(-0.12, 0.12, (12, 12))
    level = 0.12 + 0.62 * (home[:, None] == home) + noise + noise.T
    np.fill_diagonal(level, 1)
    return tiles(shade(1 - level.ravel(), "magma", 0.2), 12, 8, 8, 80, 80)


# metacells


if __name__ == "__main__":
    plots = set(bp.pl.__all__)
    if odd := plots ^ set(DRAWINGS):
        raise SystemExit(f"Draw or remove: {sorted(odd)}")
    home = (DOCS / "index.md").read_text()
    if lost := [p for p in sorted(plots) if f"thumb/{p}.svg" not in home]:
        raise SystemExit(f"Not in docs/index.md: {lost}")
    folder = DOCS / "img" / "thumb"
    folder.mkdir(exist_ok=True)
    for name, draw in DRAWINGS.items():
        marks = "".join(draw())
        head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">'
        (folder / f"{name}.svg").write_text(f"{head}{marks}</svg>\n")
    print(f"{len(DRAWINGS)} drawings in {folder}")
