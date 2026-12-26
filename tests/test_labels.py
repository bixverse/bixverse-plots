import itertools
import warnings
from typing import Any, cast

import bixverse as bv
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
import textalloc
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure, SubFigure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.transforms import Bbox

from bixverse_plots.labels import _extent, _untangle, annotate_embedding

MM = 25.4
pytestmark = pytest.mark.usefixtures("nature")


def _embedding(sizes: dict[str, int] | int, seed: int = 1) -> pl.DataFrame:
    """Gaussian blobs with separated centres and unequal sizes."""
    rng = np.random.default_rng(seed)
    if isinstance(sizes, int):
        sizes = {f"c{i:02d}": int(rng.integers(55, 2600)) for i in range(sizes)}
    centres: list[np.ndarray] = []
    while len(centres) < len(sizes):
        new = rng.uniform(-10, 10, 2)
        if all(np.linalg.norm(new - c) > 2.2 for c in centres):
            centres.append(new)
    xy = np.vstack(
        [
            rng.normal(c, 0.7, (n, 2))
            for c, n in zip(centres, sizes.values(), strict=True)
        ]
    )
    return pl.DataFrame(
        {
            "dim_1": xy[:, 0],
            "dim_2": xy[:, 1],
            "cell_type": np.repeat(list(sizes), list(sizes.values())),
        }
    )


def _draw(frame: pl.DataFrame, ax: Axes | None = None) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(136 / MM, 95 / MM))
    ax.scatter(frame["dim_1"], frame["dim_2"], s=0.5, lw=0)
    ax.margins(0.24)  # room round the points for the boxes
    return ax


def _root(ax: Axes) -> Figure:
    figure = ax.get_figure(root=True)
    assert isinstance(figure, Figure)
    return figure


def _patches(ax: Axes) -> dict[str, FancyBboxPatch]:
    """The boxed labels on the axes, by their text."""
    return {
        t.get_text(): patch
        for t in ax.texts
        if (patch := t.get_bbox_patch()) is not None
    }


def _boxes(ax: Axes) -> list[Bbox]:
    _root(ax).canvas.draw()
    return [patch.get_window_extent() for patch in _patches(ax).values()]


def _legend(ax: Axes) -> Legend:
    legend = ax.get_legend()
    assert legend is not None
    return legend


def _legend_texts(ax: Axes) -> list[str]:
    return [t.get_text() for t in _legend(ax).get_texts()]


def _assert_clean(ax: Axes, frame: pl.DataFrame, n_clusters: int) -> None:
    boxes, area = _boxes(ax), ax.get_window_extent()
    points = ax.transData.transform(frame.select("dim_1", "dim_2").to_numpy())
    assert len(boxes) == n_clusters
    assert not any(b.count_contains(points) for b in boxes)
    assert not any(a.overlaps(b) for a, b in itertools.combinations(boxes, 2))
    assert all(area.contains(b.x0, b.y0) and area.contains(b.x1, b.y1) for b in boxes)


def test_labels_are_off_by_default() -> None:
    frame = _embedding(3)
    ax = annotate_embedding(_draw(frame), frame, "cell_type")
    assert not _boxes(ax)


def test_legend_shows_cell_counts() -> None:
    frame = _embedding({"B cells": 55, "T cells": 1204})
    ax = annotate_embedding(_draw(frame), frame, "cell_type")
    assert _legend_texts(ax) == ["B cells (55)", "T cells (1,204)"]


def test_replaces_the_bixverse_legend_and_axis_labels() -> None:
    frame = _embedding(3)
    _, ax = plt.subplots(figsize=(136 / MM, 95 / MM))
    bv.pl.embedding_plot(frame, "umap", "cell_type", ax=ax)
    annotate_embedding(ax, frame, "cell_type")
    assert [a for a in ax.get_children() if isinstance(a, Legend)] == [ax.get_legend()]
    assert not ax.axison
    assert {"UMAP1", "UMAP2"} <= {t.get_text() for t in ax.texts}


@pytest.mark.parametrize("seed", range(1, 6))
def test_boxes_stay_off_points_and_apart(seed: int) -> None:
    frame = _embedding(16, seed)
    ax = annotate_embedding(_draw(frame), frame, "cell_type", labels=True)
    _assert_clean(ax, frame, 16)


def test_box_and_connector_take_the_cluster_colour() -> None:
    frame = _embedding({"a": 200, "b": 300})
    colours = {"a": "#ff0000", "b": "#0000ff"}
    ax = annotate_embedding(
        _draw(frame), frame, "cell_type", labels=True, colours=colours
    )
    edges = {k: to_hex(v.get_edgecolor()) for k, v in _patches(ax).items()}
    assert edges == colours
    assert {to_hex(line.get_color()) for line in ax.lines} == set(colours.values())


@pytest.mark.parametrize("kind", ["strings", "enum", "integers"])
def test_default_colours_match_embedding_plot(kind: str) -> None:
    frame = _embedding(12)
    names = frame["cell_type"].unique(maintain_order=True).to_list()
    if kind == "enum":
        frame = frame.with_columns(
            pl.col("cell_type").cast(pl.Enum([*names[::-1], "unused"]))
        )
    elif kind == "integers":
        frame = frame.with_columns(
            cell_type=pl.col("cell_type").str.slice(1).cast(pl.Int64)
        )
    # only numbers need discrete=True; on an Enum it would drop the level order
    ax = bv.pl.embedding_plot(
        frame, "umap", "cell_type", discrete=True if kind == "integers" else None
    )
    points = np.asarray(ax.collections[0].get_facecolor())
    drawn = {
        str(value): to_hex(points[i])
        for i, value in enumerate(frame["cell_type"].to_list())
    }
    annotate_embedding(ax, frame, "cell_type")
    handles = cast(list[Patch], _legend(ax).legend_handles)
    swatches = {
        text.rsplit(" (", 1)[0]: to_hex(handle.get_facecolor())
        for text, handle in zip(_legend_texts(ax), handles, strict=True)
    }
    assert swatches == drawn
    if kind == "integers":
        assert list(swatches) == [str(i) for i in range(12)]
    if kind == "enum":
        assert list(swatches) == names[::-1]


def test_null_labels_are_skipped() -> None:
    frame = _embedding({"a": 100, "b": 100}).with_columns(
        cell_type=pl.when(pl.col("cell_type") == "a").then(pl.col("cell_type"))
    )
    ax = annotate_embedding(_draw(frame), frame, "cell_type", labels=True)
    assert _legend_texts(ax) == ["a (100)"]
    assert len(_boxes(ax)) == 1


@pytest.mark.parametrize("n_clusters", [3, 12])
def test_works_in_a_subfigure(n_clusters: int) -> None:
    frame = _embedding(n_clusters)
    figure = plt.figure(figsize=(183 / MM, 95 / MM))
    panels = figure.subfigures(1, 2, width_ratios=[3, 1])
    left = cast(list[SubFigure], panels)[0]
    ax = _draw(frame, left.subplots())
    annotate_embedding(ax, frame, "cell_type", labels=True)
    assert len(_boxes(ax)) == n_clusters
    assert "get_figure" not in vars(ax)


def test_many_cells_are_thinned_for_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    real, given = textalloc.allocate, []

    def spy(*args: Any, **kwargs: Any) -> Any:
        given.append(len(kwargs["x_scatter"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(textalloc, "allocate", spy)
    frame = _embedding({"a": 150_000, "b": 100_000, "c": 50_000})
    ax = annotate_embedding(_draw(frame), frame, "cell_type", labels=True)
    assert given[0] < 40_000
    _assert_clean(ax, frame, 3)


# 45 long names cannot fit on one column; matplotlib says so too
@pytest.mark.filterwarnings("ignore:constrained_layout not applied")
def test_too_many_clusters_warns() -> None:
    frame = _embedding({f"CD4+ T cells naive {i}": 60 for i in range(45)})
    _, ax = plt.subplots(figsize=(89 / MM, 60 / MM))
    with pytest.warns(UserWarning, match="label") as caught:
        annotate_embedding(_draw(frame, ax), frame, "cell_type", labels=True)
    assert len([w for w in caught if "label" in str(w.message)]) == 1
    assert len(_boxes(ax)) == 45


def test_long_legend_wraps_into_columns() -> None:
    frame = _embedding({f"c{i:02d}": 20 for i in range(45)})
    ax = annotate_embedding(_draw(frame), frame, "cell_type")
    figure = _root(ax)
    figure.canvas.draw()
    box = _legend(ax).get_window_extent()
    assert box.y0 >= 0 and box.y1 <= figure.bbox.height


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"label_by": "cell_typ"}, "cell_typ"),
        ({"label_by": "cell_type", "colours": {"c00": "#ff0000"}}, "colours"),
    ],
)
def test_bad_input_raises(kwargs: dict, match: str) -> None:
    frame = _embedding(2)
    with pytest.raises(ValueError, match=match):
        annotate_embedding(_draw(frame), frame, **kwargs)


def test_no_swap_that_trades_a_line_under_a_box_for_a_long_connector() -> None:
    # a's line runs under c's box; every free place is taken by points, and only
    # swapping a with the far b would clear it, at five times the line length
    figure = Figure(figsize=(6, 4), dpi=100)
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 600), ylim=(0, 400))  # data units are pixels
    anchors = np.array([(100.0, 100.0), (500.0, 320.0), (100.0, 140.0)])
    centres = [(100, 200), (500, 300), (100, 150)]
    box = {"boxstyle": "square,pad=0.2"}
    placed = [
        ax.text(*at, name, ha="center", va="center", fontsize=6, bbox=box)
        for at, name in zip(centres, "abc", strict=True)
    ]
    lines: list[Line2D | None] = [
        ax.plot([at[0], x], [at[1], y])[0]
        for at, (x, y) in zip(centres, anchors, strict=True)
    ]
    figure.canvas.draw()
    grid = np.stack(np.meshgrid(np.arange(5, 600, 5), np.arange(5, 400, 5)), -1)
    grid = grid.reshape(-1, 2).astype(float)
    for text in placed:
        hole = _extent(text).expanded(1.3, 1.5)
        inside = (grid > (hole.x0, hole.y0)) & (grid < (hole.x1, hole.y1))
        grid = grid[~inside.all(axis=1)]
    before = [text.get_position() for text in placed]
    left = _untangle(ax, anchors, grid, placed, lines)
    assert [text.get_position() for text in placed] == before
    assert left == 1


def test_many_long_names_become_numbers_keyed_to_the_legend() -> None:
    names = [f"activated CD4 effector memory state {i:02d}" for i in range(25)]
    frame = _embedding(dict.fromkeys(names, 100))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ax = annotate_embedding(_draw(frame), frame, "cell_type", labels=True)
    assert sorted(_patches(ax), key=int) == [str(i) for i in range(1, 26)]
    assert _legend_texts(ax)[2] == f"\u20073  {names[2]} (100)"  # under 10
    _assert_clean(ax, frame, 25)


def test_the_arrows_of_a_map_are_named_in_one_size() -> None:
    frame = _embedding(3)
    ax = annotate_embedding(_draw(frame), frame, "cell_type")
    sizes = {t.get_fontsize() for t in ax.texts if t.get_text().startswith("UMAP")}
    assert sizes == {6}


@pytest.mark.parametrize(("crossed", "apart"), [(1, 39), (13, 0)])
def test_only_a_large_tangle_is_left_alone(crossed: int, apart: int) -> None:
    # 41 labels with one crossing are untangled; 26 labels in crossings are not
    figure = Figure(figsize=(14, 4), dpi=100)
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1400), ylim=(0, 400))  # data units are pixels
    anchors, centres = [], []
    for i in range(crossed):  # two connectors that cross
        anchors += [(50.0 + 100 * i, 100.0), (90.0 + 100 * i, 100.0)]
        centres += [(90.0 + 100 * i, 160.0), (50.0 + 100 * i, 160.0)]
    for i in range(apart):
        anchors.append((200.0 + 30 * i, 300.0))
        centres.append((200.0 + 30 * i, 340.0))
    placed = [ax.text(x, y, "a", ha="center", fontsize=6) for x, y in centres]
    for text in placed:
        text.set_bbox({"boxstyle": "square,pad=0.2"})
    lines: list[Line2D | None] = [
        ax.plot([c[0], a[0]], [c[1], a[1]])[0]
        for c, a in zip(centres, anchors, strict=True)
    ]
    figure.canvas.draw()
    before = [text.get_position() for text in placed]
    left = _untangle(ax, np.array(anchors), np.zeros((0, 2)), placed, lines)
    large = 2 * crossed > 25
    assert (left >= 100) == large
    assert ([text.get_position() for text in placed] == before) == large


@pytest.mark.parametrize(("width", "numbered"), [(136, False), (80, True)])
def test_names_become_numbers_by_the_room_the_legend_leaves(
    width: int, numbered: bool
) -> None:
    names = [f"cell type number {i}" for i in range(8)]
    frame = _embedding(dict.fromkeys(names, 100))
    _, ax = plt.subplots(figsize=(width / MM, 60 / MM))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a small map may stay full
        ax = annotate_embedding(_draw(frame, ax), frame, "cell_type", labels=True)
    assert ("1" in _patches(ax)) == numbered
