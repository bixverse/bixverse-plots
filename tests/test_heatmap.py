import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from matplotlib.collections import QuadMesh
from matplotlib.offsetbox import DrawingArea
from matplotlib.text import Text

from bixverse_plots.pl import (
    gene_trend_heatmap_plot,
    heatmap_plot,
    program_similarity_plot,
)

pytestmark = pytest.mark.usefixtures("nature")


@pytest.fixture
def expression() -> pl.DataFrame:
    """Three control and three stimulated samples."""
    return pl.DataFrame(
        {
            "condition": ["ctrl", "stim"] * 3,
            "up1": [1.0, 5.0, 1.2, 5.2, 0.8, 4.8],
            "up2": [2.0, 4.0, 2.1, 4.1, 1.9, 3.9],
            "down1": [6.0, 2.0, 6.1, 2.1, 5.9, 1.9],
            "flat": [3.0] * 6,
        }
    )


def test_drawn_at_the_size_asked_without_warnings_or_changed_settings(
    expression: pl.DataFrame, tmp_path: Path
) -> None:
    before = dict(plt.rcParams)
    genes = ["up1", "up2", "down1"]
    plot = heatmap_plot(expression, genes, "condition", scale=False).size(6, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert plot.figure.get_size_inches().tolist() == [6, 4]
        plot.save(tmp_path / "heatmap.png", dpi=200)
    assert dict(plt.rcParams) == before
    natural = heatmap_plot(expression, genes, "condition", scale=False)
    natural.save(tmp_path / "natural.png", dpi=200)
    ink = (plt.imread(tmp_path / "natural.png")[..., :3] < 0.99).any(axis=2)
    rows, columns = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    blank = [rows[0], ink.shape[0] - 1 - rows[-1]]
    blank += [columns[0], ink.shape[1] - 1 - columns[-1]]
    assert max(blank) <= 0.1 * 200, blank  # 2.5 mm


def test_a_strip_over_many_cells_is_one_image_in_a_pdf() -> None:
    n = 400  # drawn as vectors, white lines would show between the cells
    cells = pl.DataFrame({"cell_type": ["B", "T"] * (n // 2), "g": np.arange(n) / n})
    figure = heatmap_plot(cells, ["g"], "cell_type", scale=False).figure
    strips = [m for m in figure.findobj(QuadMesh) if np.size(m.get_array()) == n // 2]
    assert len(strips) == 4  # tiles and strip of both types
    assert all(m.get_rasterized() for m in strips)


def test_every_key_of_a_heatmap_is_upright_and_in_one_column(sc) -> None:
    trends = pl.DataFrame(
        {
            "branch": ["A"] * 3 + ["B"] * 3,
            "gene": ["g"] * 6,
            "pseudotime": [0.0, 0.5, 1.0] * 2,
            "expression": [0.0, 1.0, 2.0, 1.0, 0.5, 0.0],
        }
    )
    weights = pl.DataFrame(
        {"gene_id": list("abcd"), "p1": [4.0, 3, 0, 0], "p2": [0.0, 0, 3, 4]}
    )
    plots = [
        heatmap_plot(sc, ["g0", "g20"], "cell_type", annotation_key="condition"),
        gene_trend_heatmap_plot(trends),
        program_similarity_plot(
            weights, 2, n_genes=2, annotation={"p1": "ctrl", "p2": "stim"}
        ),
    ]
    for plot in plots:
        figure = plot.figure
        figure.canvas.draw()
        bars, lefts = [], []
        for area in figure.findobj(DrawingArea):
            numbers = [t for t in area.get_children() if isinstance(t, Text)]
            if len(numbers) > 1:
                bars.append(area)
                assert len({round(t.get_position()[0], 3) for t in numbers}) == 1
            lefts.append(area.get_window_extent().x0)
        assert bars and len(lefts) > 1
        assert max(lefts) - min(lefts) < 1  # pixels


def test_a_short_heatmap_makes_room_for_all_its_keys() -> None:
    trends = pl.DataFrame(
        [
            (branch, f"g{g}", t, t * g)
            for branch in ("A", "B")
            for g in range(4)
            for t in (0.0, 0.5, 1.0)
        ],
        schema=["branch", "gene", "pseudotime", "expression"],
        orient="row",
    )
    names = [f"p{i}" for i in range(8)]
    table = np.random.default_rng(0).random((40, 8))
    weights = pl.DataFrame(dict(zip(names, table.T, strict=True))).insert_column(
        0, pl.Series("gene_id", [f"g{i}" for i in range(40)])
    )
    levels = {n: f"a rather long sample name {i}" for i, n in enumerate(names)}
    for plot in (
        gene_trend_heatmap_plot(trends),
        program_similarity_plot(weights, 2, n_genes=5, annotation=levels),
    ):
        figure = plot.figure
        figure.canvas.draw()
        page = figure.bbox.padded(1)
        keys = plot.ax.layout.get_legend_ax()
        for text in keys.findobj(Text):
            if text.get_visible() and text.get_text():
                box = text.get_window_extent()
                assert page.contains(box.x0, box.y0), text.get_text()
                assert page.contains(box.x1, box.y1), text.get_text()


def test_names_that_turn_upright_in_a_panel_stay_within_its_height() -> None:
    names = [f"Cell type number {i}" for i in range(6)]
    cells = pl.DataFrame(
        {
            "cell_type": np.repeat(names, 20),
            **{g: np.random.default_rng(0).random(120) for g in "abcd"},
        }
    )
    plot = heatmap_plot(
        cells,
        feature_grouping=dict.fromkeys("abcd", "G"),
        groupby="cell_type",
        scale=False,
    )
    panel = plot | (lambda ax: ax.plot([0, 1]))
    assert panel.size(5, 3).figure.get_size_inches().tolist() == [5, 3]


def test_upright_names_that_are_moved_stay_on_the_page() -> None:
    names = [f"{i} ({size})" for i, size in enumerate([2000] * 10 + [10] * 6, 100)]
    sizes = [2000] * 10 + [10] * 6
    cells = pl.DataFrame(
        {
            "cell_type": np.repeat(names, sizes),
            **{g: np.random.default_rng(0).random(sum(sizes)) for g in "abcd"},
        }
    )
    figure = heatmap_plot(cells, list("abcd"), "cell_type", scale=False).figure
    figure.canvas.draw()
    texts = [t for a in figure.axes for t in a.texts if t.get_text()[:3].isdigit()]
    assert len(texts) == 16
    assert max(t.get_window_extent().y1 for t in texts) <= figure.bbox.y1
