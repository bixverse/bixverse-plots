import io
import itertools
import warnings
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from matplotlib.collections import LineCollection, PathCollection, QuadMesh
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.offsetbox import DrawingArea
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from bixverse_plots.pl import (
    deg_heatmap_plot,
    gene_trend_heatmap_plot,
    heatmap_plot,
    program_similarity_plot,
    volcano_plot,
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


@pytest.fixture
def results() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature_id": ["up2", "up1", "down1", "flat"],
            "log_fc": [2.0, 3.0, -3.0, 0.0],
            "fdr": [1e-3, 1e-5, 1e-4, 0.9],
        }
    )


def _render(expression: pl.DataFrame, results: pl.DataFrame, **kwargs) -> Figure:
    figure = deg_heatmap_plot(expression, results, "condition", **kwargs).figure
    figure.canvas.draw()
    return figure


def _texts(figure: Figure) -> dict[str, Text]:
    return {t.get_text(): t for t in figure.findobj(Text) if t.get_text()}


def _left_to_right(figure: Figure, *names: str) -> bool:
    x = [_texts(figure)[n].get_window_extent().x0 for n in names]
    return x == sorted(x)


def _blocks(figure: Figure) -> list[np.ndarray]:
    """The tiles, block by block: top left, top right, bottom left, bottom right."""
    places = [
        (axes.get_window_extent(), mesh)
        for mesh in figure.findobj(QuadMesh)
        if (axes := mesh.axes) is not None
    ]
    # the colour bar and the strips are meshes too: only the tiles are rasterised
    tiles = [(b, m) for b, m in places if m.get_rasterized()]
    tiles.sort(key=lambda t: (-t[0].y0, t[0].x0))
    return [np.asarray(m.get_array()) for _, m in tiles]


def test_drawn_without_layout_warnings_or_changed_settings(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    before = dict(plt.rcParams)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        figure = _render(expression, results)
        # saving twice must not switch the style's constrained layout back on
        figure.savefig(io.BytesIO(), bbox_inches="tight")
        figure.savefig(io.BytesIO())
        figure.canvas.draw()  # back to screen resolution before measuring
    assert dict(plt.rcParams) == before
    # everything is inside the figure, so a plain savefig cuts nothing off
    inside = figure.bbox.padded(1)
    for text in _texts(figure).values():
        box = text.get_window_extent()
        assert inside.contains(box.x0, box.y0), text.get_text()
        assert inside.contains(box.x1, box.y1), text.get_text()


def test_the_column_arguments_are_those_of_the_volcano_plot(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    results = results.rename({"feature_id": "gene", "log_fc": "lfc", "fdr": "padj"})
    given: dict[str, Any] = {
        "label": "gene",
        "log_fc": "lfc",
        "fdr": "padj",
        "n_genes": 1,
    }
    volcano = volcano_plot(results, **given).ax
    named = {t.get_text() for t in volcano.texts if t.get_bbox_patch()}
    assert named == {"up1", "down1"}
    assert named <= set(_texts(_render(expression, results, **given)))


def test_tiles_are_rasterised(expression: pl.DataFrame, results: pl.DataFrame) -> None:
    shapes = [b.shape for b in _blocks(_render(expression, results))]
    assert shapes == [(3, 3), (3, 3)]


def test_a_strip_over_many_cells_is_one_image_in_a_pdf() -> None:
    n = 400  # drawn as vectors, white lines would show between the cells
    cells = pl.DataFrame({"cell_type": ["B", "T"] * (n // 2), "g": np.arange(n) / n})
    figure = heatmap_plot(cells, ["g"], "cell_type", scale=False).figure
    strips = [m for m in figure.findobj(QuadMesh) if np.size(m.get_array()) == n // 2]
    assert len(strips) == 4  # tiles and strip of both types
    assert all(m.get_rasterized() for m in strips)


def test_gene_names_are_italic(expression: pl.DataFrame, results: pl.DataFrame) -> None:
    texts = _texts(_render(expression, results))
    assert texts["up1"].get_fontstyle() == "italic"


@pytest.mark.parametrize(
    ("samples", "title"), [(4, "row z-score"), (20, "row z-score\nclipped at ±2")]
)
def test_colour_bar_is_named_and_clear_of_its_ticks(
    results: pl.DataFrame, samples: int, title: str
) -> None:
    # with many samples one far-off value passes two standard deviations
    values = [9.0] + [1.0] * (samples - 1)
    spiked = pl.DataFrame(
        {
            "condition": ["ctrl", "stim"] * (samples // 2),
            "up1": values,
            "up2": [1.0, 2.0] * (samples // 2),
            "down1": [2.0, 1.0] * (samples // 2),
        }
    )
    texts = _texts(_render(spiked, results))
    name, top = texts[title], texts["2"]
    assert name.get_fontsize() == 6
    assert not name.get_window_extent().overlaps(top.get_window_extent())


def test_sixteen_samples_fit_a_column_and_a_half(results: pl.DataFrame) -> None:
    spread = pl.DataFrame(
        {
            "condition": ["ctrl", "stim"] * 8,
            **{g: [1.0, 2.0] * 8 for g in ("up1", "up2", "down1")},
        }
    )
    assert _render(spread, results).get_size_inches()[0] * 25.4 <= 120


def test_one_tree_and_no_up_down_blocks(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    texts = _texts(_render(expression, results))
    assert not {"Up", "Down"} & set(texts)
    assert {"up1", "up2", "down1"} <= set(texts) and "flat" not in texts


def test_one_gene_has_no_tree_to_draw(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    assert "up1" in _texts(_render(expression, results, highlight=["up1"]))


def _changes(line: np.ndarray) -> int:
    return int((~np.isclose(np.diff(line), 0)).sum())


def test_like_samples_and_like_genes_sit_together() -> None:
    # two kinds of control sample and two kinds of gene, both interleaved
    a, b = [1.0, 3.0, 1.0, 3.0], [3.0, 1.0, 3.0, 1.0]
    stim = [8.0, 8.0, 8.0, 8.0]
    expression = pl.DataFrame(
        {
            "condition": ["ctrl"] * 4 + ["stim"] * 4,
            "g1": a + stim,
            "g2": b + stim,
            "g3": a + stim,
            "g4": b + stim,
        }
    )
    results = pl.DataFrame(
        {
            "feature_id": ["g1", "g2", "g3", "g4"],
            "log_fc": [2.0] * 4,
            "fdr": [1e-6, 1e-5, 1e-4, 1e-3],  # by significance they alternate
        }
    )
    ctrl, _ = _blocks(_render(expression, results))
    assert _changes(ctrl[0]) == 1  # like samples are neighbours
    assert _changes(ctrl[:, 0]) == 1  # like genes are neighbours


def test_group_of_one_sample(expression: pl.DataFrame, results: pl.DataFrame) -> None:
    lone = expression.head(3)  # ctrl, stim, ctrl
    assert "stim (n = 1)" in _texts(_render(lone, results))


def test_each_gene_has_its_fold_change_as_a_bar_with_a_number(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    figure = _render(expression, results)
    texts = _texts(figure)
    for gene, number in (
        ("up1", "3.0"),
        ("up2", "2.0"),
        ("down1", "\N{MINUS SIGN}3.0"),
    ):
        name, value = (texts[t].get_window_extent() for t in (gene, number))
        assert abs((name.y0 + name.y1) - (value.y0 + value.y1)) / 2 < 3, gene
    colours = [
        to_hex(bar.get_facecolor())
        for bar in figure.findobj(Rectangle)
        if bar.axes is not None and abs(bar.get_width()) in (2.0, 3.0)
    ]
    assert sorted(colours) == sorted(["#b54c58", "#b54c58", "#346b8a"])


@pytest.mark.parametrize(
    ("extra", "label"), [({}, "log FC"), ({"log_cpm": [1.0] * 4}, r"log$_2$ FC")]
)
def test_fold_change_is_called_log2_only_when_known(
    expression: pl.DataFrame, results: pl.DataFrame, extra: dict, label: str
) -> None:
    table = results.with_columns(**{k: pl.Series(v) for k, v in extra.items()})
    assert label in _texts(_render(expression, table))


def test_no_expression_panel(expression: pl.DataFrame, results: pl.DataFrame) -> None:
    figure = _render(expression, results)
    assert "expression" not in _texts(figure)
    assert not figure.findobj(PathCollection)


def test_fold_change_numbers_stand_well_clear_of_the_tiles(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    # a long negative number hangs left of its bar, towards the tiles
    figure = _render(expression, results.with_columns(log_fc=pl.col("log_fc") * 4))
    tiles = max(
        mesh.axes.get_window_extent().x1
        for mesh in figure.findobj(QuadMesh)
        if mesh.axes is not None and np.asarray(mesh.get_array()).shape[1] > 1
    )
    number = _texts(figure)["\N{MINUS SIGN}12.0"].get_window_extent()
    assert number.x0 - tiles > 0.08 * figure.dpi  # at least 2 mm


def test_colour_bar_is_right_of_the_side_plots(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    figure = _render(expression, results)
    name = _texts(figure)["row z-score"].get_window_extent()
    assert name.x0 > _texts(figure)["log FC"].get_window_extent().x1


def test_n_genes_each_way(expression: pl.DataFrame, results: pl.DataFrame) -> None:
    texts = _texts(_render(expression, results, n_genes=1))
    assert {"up1", "down1"} <= set(texts) and "up2" not in texts


def test_tiles_are_z_scores_in_group_blocks(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    ctrl, stim = _blocks(_render(expression, results))
    assert ctrl.shape == stim.shape == (3, 3)
    both = np.hstack([ctrl, stim])
    assert both.mean(axis=1) == pytest.approx([0, 0, 0])
    assert both.std(axis=1, ddof=1) == pytest.approx([1, 1, 1])


def test_groups_follow_the_enum_order(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    ctrl, stim = "ctrl (n = 3)", "stim (n = 3)"  # n is samples, not cells
    assert _left_to_right(_render(expression, results), ctrl, stim)
    order = pl.Enum(["stim", "ctrl"])
    flipped = expression.with_columns(pl.col("condition").cast(order))
    assert _left_to_right(_render(flipped, results), stim, ctrl)


def test_highlight_and_a_constant_gene(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    figure = _render(expression, results, highlight=["up1", "flat"])
    assert "down1" not in _texts(figure)
    assert all(np.isfinite(b).all() for b in _blocks(figure))


@pytest.mark.parametrize(
    ("change", "kwargs", "match"),
    [
        (lambda e: e.drop("up1"), {}, "up1"),
        (lambda e: e.drop("condition"), {}, "condition"),
        (lambda e: e, {"fdr_threshold": 1e-9}, "cutoffs"),
        (lambda e: e.with_columns(up1=pl.lit(None, pl.Float64)), {}, "up1"),
        (lambda e: e.head(1), {}, "two samples"),
    ],
)
def test_bad_input_raises(
    expression: pl.DataFrame,
    results: pl.DataFrame,
    change,
    kwargs: dict,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        deg_heatmap_plot(change(expression), results, "condition", **kwargs).ax


def test_feature_labels_name_the_rows(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    texts = _texts(_render(expression, results, feature_labels={"up1": "Up one"}))
    assert "Up one" in texts and "up1" not in texts and "up2" in texts


def test_gene_names_end_beside_the_tiles(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    long = {"up1": "a_very_long_gene_id_ENSG00000000001"}
    texts = _texts(_render(expression, results, feature_labels=long))
    ends = [texts[t].get_window_extent().x1 for t in (long["up1"], "up2", "down1")]
    assert np.ptp(ends) < 1


def test_the_longest_gene_name_stands_clear_of_the_tree(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    long = {"up1": "a_very_long_gene_id_ENSG00000000001"}
    figure = _render(expression, results, feature_labels=long)
    name = _texts(figure)[long["up1"]].get_window_extent()
    lines = [c for ax in figure.axes for c in ax.collections
             if isinstance(c, LineCollection)]  # fmt: skip
    tips = [
        c.get_transform().transform(np.vstack(c.get_segments()))[:, 0].max()
        for c in lines
    ]
    assert name.x0 - min(tips) > 0.025 * figure.dpi


@pytest.mark.parametrize(("ctrl", "stim"), [(8, 8), (2, 1), (15, 1)])
def test_long_group_names_stay_inside_their_header(
    results: pl.DataFrame, ctrl: int, stim: int
) -> None:
    names = ["untreated control"] * ctrl + ["interferon beta stimulated"] * stim
    values = [float(i) for i in range(ctrl + stim)]
    table = pl.DataFrame(
        {"condition": names, **{g: values for g in ("up1", "up2", "down1")}}
    )
    figure = _render(table, results)
    headers = [t for t in figure.findobj(Text) if "(n = " in t.get_text()]
    assert len(headers) == 2
    for text in headers:
        assert text.axes is not None
        box, block = text.get_window_extent(), text.axes.get_window_extent()
        assert box.x0 >= block.x0 - 1 and box.x1 <= block.x1 + 1, text.get_text()
        assert box.y0 >= block.y0 - 1 and box.y1 <= block.y1 + 1, text.get_text()
    assert figure.get_size_inches()[0] <= 7.2


def test_a_gene_with_two_rows_of_results_is_named(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    twice = pl.concat([results, results])
    with pytest.raises(ValueError, match=r"one row per gene.*up1"):
        deg_heatmap_plot(expression, twice, "condition").ax


def test_the_size_asked_for_is_the_size_drawn(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    natural = deg_heatmap_plot(expression, results, "condition")
    sized = natural.size(6, 4)
    assert tuple(sized.figure.get_size_inches()) == (6.0, 4.0)
    sized.figure.canvas.draw()
    tiles = _blocks(sized.figure)
    assert len(tiles) == len(_blocks(natural.figure))
    edge = sized.figure.bbox
    for text in _texts(sized.figure).values():
        box = text.get_window_extent()
        assert box.x0 >= edge.x0 and box.x1 <= edge.x1, text.get_text()
        assert box.y0 >= edge.y0 and box.y1 <= edge.y1, text.get_text()


def test_ensembl_suffixes_are_dropped_from_the_rows(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    long = "up1_ENSG00000258227"
    table = results.with_columns(pl.col("feature_id").replace("up1", long))
    texts = _texts(_render(expression.rename({"up1": long}), table))
    assert "up1" in texts and long not in texts


def test_saved_heatmap_has_no_wide_empty_border(
    expression: pl.DataFrame, results: pl.DataFrame, tmp_path: Path
) -> None:
    file = tmp_path / "heatmap.png"
    deg_heatmap_plot(expression, results, "condition").save(file, dpi=200)
    ink = (plt.imread(file)[..., :3] < 0.99).any(axis=2)
    rows, columns = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    blank = [rows[0], ink.shape[0] - 1 - rows[-1]]
    blank += [columns[0], ink.shape[1] - 1 - columns[-1]]
    assert max(blank) <= 0.1 * 200, blank  # 2.5 mm


def _tile_width(figure: Figure) -> float:
    """Inches from the first block of tiles to the last."""
    boxes = [
        mesh.axes.get_window_extent()
        for mesh in figure.findobj(QuadMesh)
        if mesh.axes is not None and np.asarray(mesh.get_array()).shape[1] > 1
    ]
    return (max(b.x1 for b in boxes) - min(b.x0 for b in boxes)) / figure.dpi


@pytest.mark.parametrize("change", [-0.6, 1.5])
def test_another_width_resizes_the_tiles_and_not_the_room_for_names(
    results: pl.DataFrame, change: float
) -> None:
    long = "a_rather_long_gene_name_here"
    spread = pl.DataFrame(
        {
            "condition": ["ctrl", "stim"] * 8,
            **{g: [1.0, 2.0] * 8 for g in ("up1", "up2", "down1")},
        }
    )
    natural = deg_heatmap_plot(
        spread, results, "condition", feature_labels={"up1": long}
    )
    width, height = natural.figure.get_size_inches()
    sized = natural.size(width + change, height).figure
    sized.canvas.draw()
    natural.figure.canvas.draw()
    assert _tile_width(sized) - _tile_width(natural.figure) == pytest.approx(
        change, abs=0.02
    )
    name = _texts(sized)[long].get_window_extent()
    trees = [  # the dendrogram of the genes: the axes left of the names
        a.get_window_extent()
        for a in sized.axes
        if a.has_data() and a.get_window_extent().x0 < name.x0
    ]
    assert trees and max(t.x1 for t in trees) <= name.x0
    assert name.x0 - max(t.x1 for t in trees) < 0.15 * sized.dpi


def test_colour_bar_stays_clear_of_the_longest_fold_change_number() -> None:
    # equal fold changes: every row's number reaches as far right as it can
    genes = [f"g{i}" for i in range(12)]
    values = {g: [1.0, 2.0, 1.5, 2.5] for g in genes}
    spread = pl.DataFrame({"condition": ["ctrl", "stim"] * 2, **values})
    table = pl.DataFrame(
        {"feature_id": genes, "log_fc": [88.8] * 12, "fdr": [1e-5] * 12}
    )
    texts = [t for t in _render(spread, table).findobj(Text) if t.get_text()]
    numbers = [t.get_window_extent() for t in texts if t.get_text() == "88.8"]
    bar = [t for t in texts if t.get_text() in ("row z-score", "\N{MINUS SIGN}2")]
    assert numbers and len(bar) == 2
    for text in bar:
        box = text.get_window_extent().padded(3)
        assert not any(box.overlaps(n) for n in numbers), text.get_text()


def test_conditions_are_a_grey_strip_under_their_names(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    figure = _render(expression, results)
    names = [_texts(figure)[f"{c} (n = 3)"] for c in ("ctrl", "stim")]
    assert len({n.get_color() for n in names}) == 1
    tiles = max(m.axes.get_window_extent().y1 for m in _tiles(figure))
    assert all(n.get_window_extent().y0 > tiles + 0.07 * figure.dpi for n in names)


def _tiles(figure: Figure) -> list[Any]:
    return [m for m in figure.findobj(QuadMesh) if cast(Any, m).get_rasterized()]


def test_fold_changes_are_read_from_their_numbers_not_an_axis_too(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    figure = _render(expression, results)
    number = _texts(figure)["3.0"]
    bars = number.axes
    assert bars is not None
    assert not bars.xaxis.get_visible()
    assert not bars.spines["bottom"].get_visible()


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
        heatmap_plot(sc, ["g0", "g20"], "cell_type", annotation="condition"),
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


def _donors() -> pl.DataFrame:
    """Donors 1015, 101 and 107 in both conditions, rows shuffled."""
    return pl.DataFrame(
        {
            "condition": ["ctrl", "stim", "ctrl", "stim", "ctrl", "stim"],
            "donor": ["1015", "107", "101", "1015", "107", "101"],
            "up1": [1.0, 5.0, 1.2, 5.2, 0.8, 4.8],
            "up2": [2.0, 4.0, 2.1, 4.1, 1.9, 3.9],
            "down1": [6.0, 2.0, 6.1, 2.1, 5.9, 1.9],
        }
    )


def test_deg_heatmap_pair_orders_the_donors_alike_in_both_conditions(
    results: pl.DataFrame,
) -> None:
    figure = _render(_donors(), results, id="donor")
    names = [t for t in figure.findobj(Text) if t.get_text() in ("101", "107", "1015")]
    names.sort(key=lambda t: t.get_window_extent().x0)
    assert [t.get_text() for t in names] == ["101", "107", "1015"] * 2
    assert {t.get_rotation() for t in names} == {90.0}
    # the same z-scores in the new order; a block is one condition
    donors = _donors()
    genes = [t for t in ("up1", "up2", "down1")]
    values = donors.select(genes).to_numpy()
    scores = (values - values.mean(axis=0)) / values.std(axis=0, ddof=1)
    order = sorted(range(3), key=lambda i: int(donors["donor"][2 * i]))
    ctrl, _ = _blocks(figure)
    drawn = {tuple(np.round(row, 6)) for row in ctrl}
    assert drawn == {
        tuple(np.round(scores[[2 * i for i in order], g], 6)) for g in range(3)
    }


def test_deg_heatmap_pair_refuses_a_donor_twice_in_a_condition(
    results: pl.DataFrame,
) -> None:
    twice = _donors().with_columns(donor=pl.lit("101"))
    with pytest.raises(ValueError, match="two samples"):
        _render(twice, results, id="donor")
    with pytest.raises(ValueError, match="nope"):
        _render(twice, results, id="nope")


def test_deg_heatmap_level_is_a_column_of_numbers_beside_the_fold_changes(
    expression: pl.DataFrame, results: pl.DataFrame
) -> None:
    cpm = results.with_columns(log_cpm=pl.Series([6.25, 9.0, 7.84, 1.0]))
    figure = _render(expression, cpm, level="log_cpm")
    texts = _texts(figure)
    head = texts["mean\nlog$_2$ CPM"]
    fold = texts["log$_2$ FC"]
    assert to_hex(fold.get_color()) == "#000000"
    assert head.get_window_extent().x0 > fold.get_window_extent().x1
    for value in ("6.2", "9.0", "7.8"):
        number = texts[value]
        assert to_hex(number.get_color()) == "#6b757c"
        assert number.get_window_extent().x0 > texts["3.0"].get_window_extent().x1
    other = cpm.rename({"log_cpm": "base_mean"})
    assert "base_mean" in _texts(_render(expression, other, level="base_mean"))
    with pytest.raises(ValueError, match="nope"):
        _render(expression, cpm, level="nope")


def test_deg_heatmap_donor_names_stay_apart_in_a_small_figure(
    results: pl.DataFrame,
) -> None:
    donors = pl.DataFrame(
        {
            "condition": ["ctrl"] * 8 + ["stim"] * 8,
            "donor": [str(1000 + i % 8) for i in range(16)],
            **{g: [float(i % 5) for i in range(16)] for g in ("up1", "up2", "down1")},
        }
    )
    plot = deg_heatmap_plot(donors, results, "condition", id="donor")
    wide = plot.figure.get_size_inches()[0]
    figure = plot.size(wide - 0.6, 2.5).figure
    figure.canvas.draw()
    boxes = sorted(
        (
            t.get_window_extent()
            for t in figure.findobj(Text)
            if t.get_text().startswith("100")
        ),
        key=lambda b: b.x0,
    )
    assert len(boxes) == 16
    assert all(a.x1 <= b.x0 for a, b in itertools.pairwise(boxes))
    assert not _tree(figure)  # no room for it
    assert _tree(plot.size(wide, 2.5).figure)


def _tree(figure: Figure) -> bool:
    """Whether the gene tree is drawn."""
    figure.canvas.draw()
    return any(
        isinstance(c, LineCollection) for ax in figure.axes for c in ax.collections
    )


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
        grouping_variable="cell_type",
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
