import io
import warnings
from typing import Any, cast

import bixverse as bv
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from bixverse import params
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from scipy.stats import gaussian_kde

from bixverse_plots.dotplot import _density
from bixverse_plots.pl import dot_plot

pytestmark = pytest.mark.usefixtures("nature")

GENES = ["g1", "g2", "g3"]
PALETTE = ["#579cb5", "#776da4", "#d78a32", "#9b3339"]
BLOCKS = {"g1": "first", "g2": "second", "g3": "third"}
# level order is alphabetical; each of a, b, c peaks in one block, `none` in no block
MEANS = {"a": [0, 0, 1.0], "b": [1.0, 0, 0], "c": [0, 1.0, 0], "none": [0.1, 0.1, 0.1]}


@pytest.fixture
def dots() -> pl.DataFrame:
    """The frame of `bv.pl.extract_dot_plot_data`."""
    groups = list(MEANS)
    values = np.array([MEANS[g] for g in groups]).T.ravel()
    return pl.DataFrame(
        {
            "gene": pl.Series(np.repeat(GENES, 4), dtype=pl.Enum(GENES)),
            "group": pl.Series(groups * 3, dtype=pl.Enum(groups)),
            "mean_exp": values * 3,
            "pct_exp": values * 40,
            "scaled_exp": values,
        }
    )


@pytest.fixture
def cells() -> pl.DataFrame:
    """One row per cell, as `bv.pl.extract_gene_expression` gives them."""
    of = np.repeat(list(MEANS), 30)
    rng = np.random.default_rng(0)
    values = np.array([MEANS[g] for g in of]) * rng.uniform(2, 4, (len(of), 1))
    return pl.DataFrame({"cell_type": of, **dict(zip(GENES, values.T, strict=True))})


def _texts(ax: Axes) -> dict[str, Text]:
    ax.figure.canvas.draw()
    shown = [t for t in ax.figure.findobj(Text) if t.get_visible() and t.get_text()]
    return {t.get_text(): t for t in shown}  # unused tick labels are invisible


def _down(ax: Axes, names) -> list[str]:
    """The names from top to bottom."""
    texts = _texts(ax)
    return sorted(names, key=lambda n: -texts[n].get_window_extent().y0)


def _across(ax: Axes, names) -> list[str]:
    texts = _texts(ax)
    return sorted(names, key=lambda n: texts[n].get_window_extent().x0)


def _points(ax: Axes) -> PathCollection:
    (points,) = [c for c in ax.collections if isinstance(c, PathCollection)]
    return points


def _key_areas(ax: Axes) -> list[float]:
    """Dot areas in the size legend: 25, 50, 75 and 100 %."""
    legend = ax.get_legend()
    assert legend is not None
    handles = [h for h in legend.legend_handles if isinstance(h, Line2D)]
    return [float(h.get_markersize()) ** 2 for h in handles]


def _strip(ax: Axes) -> list[str]:
    patches = sorted(
        (p for p in ax.patches if isinstance(p, Rectangle)), key=lambda p: p.get_y()
    )
    return [to_hex(p.get_facecolor()) for p in patches]


def _nothing_touches(ax: Axes) -> None:
    texts = _texts(ax)
    # tick labels of the colour bar live in an inset, the rest on the figure
    boxes = [(n, t.get_window_extent()) for n, t in texts.items()]
    touching = [
        (a, b)
        for i, (a, x) in enumerate(boxes)
        for b, y in boxes[i + 1 :]
        if x.overlaps(y)
    ]
    assert not touching
    cast(Any, ax.figure).savefig(io.BytesIO())


def test_cell_types_are_rows_and_marker_blocks_run_down_the_diagonal(
    dots: pl.DataFrame,
) -> None:
    ax = dot_plot(dots, feature_grouping=BLOCKS).ax
    assert _across(ax, GENES) == GENES
    assert _across(ax, BLOCKS.values()) == ["first", "second", "third"]
    # b peaks in the first block, c in the second, a in the third; none is last
    assert _down(ax, MEANS) == ["b", "c", "a", "none"]
    assert _texts(ax)["g1"].get_fontstyle() == "italic"
    _nothing_touches(ax)


def test_without_blocks_the_level_order_stays(dots: pl.DataFrame) -> None:
    ax = dot_plot(dots).ax
    assert _down(ax, MEANS) == list(MEANS)
    assert "first" not in _texts(ax)


def test_group_order_is_obeyed(dots: pl.DataFrame) -> None:
    order = ["none", "c", "a", "b"]
    ax = dot_plot(dots, feature_grouping=BLOCKS, group_order=order).ax
    assert _down(ax, MEANS) == order


def test_dot_area_is_percent_on_a_fixed_scale(dots: pl.DataFrame) -> None:
    ax = dot_plot(dots).ax
    sizes = _points(ax).get_sizes()
    keys = _key_areas(ax)
    assert np.max(sizes) == pytest.approx(0.4 * keys[-1])  # 40 % stays 40 %
    assert {"% of cells", "25", "100", "Mean expression,\nscaled per gene"} <= set(
        _texts(ax)
    )


def test_strip_colours_match_the_embedding(dots: pl.DataFrame) -> None:
    colours = PALETTE
    ax = dot_plot(dots).ax
    assert _strip(ax) == [c.lower() for c in colours]
    own = dict.fromkeys(MEANS, "#000000")
    assert set(_strip(dot_plot(dots, colours=own).ax)) == {"#000000"}


@pytest.mark.parametrize("width", [3, 14])
def test_strip_stays_clear_of_the_names(dots: pl.DataFrame, width: int) -> None:
    # on a wide axes one gene column is many points: the strip must not grow with it
    _, ax = plt.subplots(figsize=(width, 3))
    dot_plot(dots, ax=ax).ax
    ax.figure.canvas.draw()
    names = [t.get_window_extent() for t in ax.get_yticklabels()]
    strip = [p.get_window_extent() for p in ax.patches if isinstance(p, Rectangle)]
    assert len(strip) == len(MEANS)
    assert not any(a.overlaps(b) for a in names for b in strip)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"feature_grouping": {"g1": "first"}}, "No block"),
        ({"group_order": ["a"]}, "group_order"),
        ({"colours": {"a": "red"}}, "colours"),
    ],
)
def test_dotplot_bad_input(dots: pl.DataFrame, kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        dot_plot(dots, **kwargs).ax


def test_reads_a_bixverse_object(tmp_path) -> None:
    counts = sp.csr_matrix(
        np.random.default_rng(0).poisson(3, (40, 3)).astype(np.uint32)
    )
    sc = bv.io.load_csr(
        tmp_path / "sc",
        counts,
        pl.DataFrame(
            {
                "cell_id": [f"c{i}" for i in range(40)],
                "cell_type": ["B", "T"] * 20,
                "label": ["ctrl"] * 20 + ["stim"] * 20,
            }
        ),
        pl.DataFrame({"gene_id": ["up", "up2", "down"]}),
        qc=params.MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
        verbose=0,
    )
    assert "up" in _texts(dot_plot(sc, ["up", "up2"], "cell_type").ax)


def test_a_gene_the_object_lacks_is_named(sc) -> None:
    with pytest.raises(ValueError, match="nope"):
        dot_plot(sc, ["g0", "nope"], "cell_type").ax


def test_a_gene_the_dot_frame_lacks_is_named(dots: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="g9"):
        dot_plot(dots, ["g1", "g9"]).ax


def test_feature_labels_rename_the_columns(dots: pl.DataFrame) -> None:
    labels = {"g1": "CD3D", "g2": "MS4A1", "g3": "LYZ"}
    ax = dot_plot(dots, feature_labels=labels).ax
    assert set(labels.values()) <= set(_texts(ax))
    assert "g1" not in _texts(ax)
    partial = _texts(dot_plot(dots, feature_labels={"g1": "CD3D"}).ax)
    assert "CD3D" in partial and "g2" in partial and "g1" not in partial


@pytest.mark.parametrize("kind", ["one row", "long names"])
def test_block_names_stay_on_the_page_and_apart(dots: pl.DataFrame, kind: str) -> None:
    long = {g: f"A long block name {g}" for g in GENES}
    if kind == "one row":
        ax = dot_plot(dots.filter(pl.col("group") == "a"), feature_grouping=BLOCKS).ax
        names = list(BLOCKS.values())
    else:
        ax = dot_plot(dots, feature_grouping=long).ax
        names = list(long.values())
    texts = _texts(ax)
    page = ax.figure.bbox
    boxes = [texts[n].get_window_extent() for n in names]
    assert all(b.y1 <= page.y1 and b.x1 <= page.x1 for b in boxes)
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])


def test_colour_key_title_is_on_the_page(dots: pl.DataFrame) -> None:
    long = dots.with_columns(
        group=pl.col("group").cast(pl.String) + " of a very long cell type name indeed",
        scaled_exp=pl.col("mean_exp"),
    )
    ax = dot_plot(long).ax
    title = _texts(ax)["Mean\nexpression"]
    assert title.get_window_extent().x1 <= ax.figure.bbox.x1


def test_a_gene_asked_twice_is_drawn_once(dots: pl.DataFrame) -> None:
    assert len(_points(dot_plot(dots, ["g1", "g2", "g1"]).ax).get_sizes()) == 8


def test_a_dot_frame_is_drawn_in_the_order_of_the_grouping(dots: pl.DataFrame) -> None:
    ax = dot_plot(dots, feature_grouping={"g3": "c", "g1": "a", "g2": "b"}).ax
    assert _across(ax, GENES) == ["g3", "g1", "g2"]


def test_keys_keep_their_size_beside_long_names(dots: pl.DataFrame) -> None:
    long = dots.with_columns(
        group=pl.col("group").cast(pl.String) + " a very long cell type name number 00"
    )
    ax = dot_plot(long).ax
    _nothing_touches(ax)  # draws
    (bar,) = ax.child_axes
    bar_box, box = bar.get_window_extent(), ax.get_window_extent()
    assert bar_box.height / ax.figure.dpi == pytest.approx(0.5, abs=0.02)
    assert bar_box.x0 > box.x1
    assert box.width / ax.figure.dpi >= 0.17 * len(GENES)


def test_both_keys_start_on_one_edge(dots: pl.DataFrame) -> None:
    ax = dot_plot(dots).ax
    texts = _texts(ax)
    (bar,) = ax.child_axes
    legend = ax.get_legend()
    assert legend is not None
    edges = [
        bar.get_window_extent().x0,
        texts["Mean expression,\nscaled per gene"].get_window_extent().x0,
        texts["% of cells"].get_window_extent().x0,
    ]
    largest = legend.legend_handles[-1]
    assert isinstance(largest, Line2D)
    box = largest.get_window_extent()
    radius = largest.get_markersize() / 2 / 72 * ax.figure.dpi
    edges.append((box.x0 + box.x1) / 2 - radius)
    # half a dot's width of play between the titles and the largest dot
    assert np.ptp(edges) / ax.figure.dpi < 0.03


@pytest.mark.parametrize("count", [2, 4])
def test_upright_block_names_squash_nothing(dots: pl.DataFrame, count: int) -> None:
    groups = list(MEANS)[:count]
    long = {g: f"Interferon response {g}" for g in GENES}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a layout that gives up warns
        few = dots.filter(pl.col("group").cast(pl.String).is_in(groups))
        ax = dot_plot(few, feature_grouping=long).ax
        figure = ax.figure
        figure.canvas.draw()
    page = figure.bbox.padded(1)
    for text in _texts(ax).values():
        box = text.get_window_extent()
        assert page.contains(box.x0, box.y0), text.get_text()
        assert page.contains(box.x1, box.y1), text.get_text()
    row = abs(np.diff(ax.transData.transform([(0, 0), (0, 1)])[:, 1])[0]) / figure.dpi
    assert row > 0.18  # inches


def test_no_numbers_under_the_genes(dots: pl.DataFrame) -> None:
    ax = dot_plot(dots).ax
    assert not any("mean at" in t for t in _texts(ax))
    assert "3.0" not in _texts(ax)
    _nothing_touches(ax)


def test_violin_density_of_a_gene_with_mostly_zeros() -> None:
    values = np.r_[np.zeros(950), np.random.default_rng(0).normal(2, 0.4, 50)]
    at = np.linspace(values.min(), values.max(), 100)
    drawn, wanted = _density(values, at), gaussian_kde(values)(at)
    np.testing.assert_allclose(drawn / drawn.max(), wanted / wanted.max(), atol=0.05)


def test_a_dot_frame_drops_rows_without_a_group(dots: pl.DataFrame) -> None:
    holed = dots.with_columns(
        group=pl.when(pl.col("group") != "none").then(pl.col("group").cast(pl.String))
    )
    ax = dot_plot(holed).ax
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b", "c"]


def test_a_gene_named_twice_is_drawn_once(sc) -> None:
    ax = dot_plot(sc, ["g0", "g20", "g0"], "cell_type").ax
    assert [t.get_text() for t in ax.get_xticklabels()] == ["g0", "g20"]
