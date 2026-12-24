import io
from typing import Any, Literal, cast

import numpy as np
import polars as pl
import pytest
from matplotlib.collections import PathCollection, PolyCollection, QuadMesh
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.text import Text

import bixverse_plots as bp
from bixverse_plots.look import lineage_colours
from bixverse_plots.pl import (
    feature_scatter_plot,
    heatmap_plot,
    stacked_violin_plot,
)

pytestmark = pytest.mark.usefixtures("nature")

GENES = ["g1", "g2"]


@pytest.fixture
def cells() -> pl.DataFrame:
    """Six cells of two types, as `bv.pl.extract_gene_expression` gives them."""
    return pl.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(6)],
            "g1": [1.0, -1.0, 2.0, -2.0, 0.5, -0.5],
            "g2": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "cell_type": ["T", "B", "T", "B", "T", "B"],
        }
    )


@pytest.fixture
def pair() -> pl.DataFrame:
    """As `bv.pl.extract_feature_pair`: 2 cells silent, 3 with both genes."""
    return pl.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(8)],
            "feature_1": [0.0, 0.0, 1.0, 0.0, 2.0, 1.5, 0.7, 3.0],
            "feature_2": [0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 2.5],
        }
    )


def _texts(figure: Figure) -> dict[str, Text]:
    figure.canvas.draw()
    shown = [t for t in figure.findobj(Text) if t.get_visible() and t.get_text()]
    return {t.get_text(): t for t in shown}


def _tiles(figure: Figure) -> list[QuadMesh]:
    """The blocks of the heatmap from left to right; the colour bar is left out."""
    figure.canvas.draw()
    meshes = [
        m for m in figure.findobj(QuadMesh) if m.axes is not None and m.get_rasterized()
    ]
    return sorted(meshes, key=lambda m: cast(Any, m.axes).get_window_extent().x0)


def _overlapping(figure: Figure) -> list[tuple[str, str]]:
    boxes = [(n, t.get_window_extent()) for n, t in _texts(figure).items()]
    return [
        (a, b)
        for i, (a, x) in enumerate(boxes)
        for b, y in boxes[i + 1 :]
        if x.overlaps(y)
    ]


def test_heatmap_blocks_cells_by_type(cells: pl.DataFrame) -> None:
    figure = heatmap_plot(cells, GENES, "cell_type").figure
    left, right = (np.asarray(m.get_array()) for m in _tiles(figure))
    # B before T, genes top to bottom, cells by the gene that is highest in the type
    np.testing.assert_allclose(left, [[-0.5, -2, -1], [0.5, 0.3, 0.1]])
    np.testing.assert_allclose(right, [[2, 1, 0.5], [0.2, 0, 0.4]])
    assert {"B (3)", "T (3)", "g1", "g2"} <= set(_texts(figure))
    assert not _overlapping(figure)


def test_heatmap_order_and_colours_of_the_types(cells: pl.DataFrame) -> None:
    figure = heatmap_plot(
        cells,
        GENES,
        "cell_type",
        group_order=["T", "B"],
        colours={"T": "#000000", "B": "#ff0000"},
        feature_labels={"g1": "CD3D", "g2": "MS4A1"},
    ).figure
    first = np.asarray(_tiles(figure)[0].get_array())
    np.testing.assert_allclose(first[0], [2, 1, 0.5])
    assert {"CD3D", "MS4A1"} <= set(_texts(figure))
    strip = [
        to_hex(c)
        for m in figure.findobj(QuadMesh)
        if not m.get_rasterized()
        for c in cast(Any, m.get_facecolor())
    ]
    assert {"#000000", "#ff0000"} <= set(strip)


def test_heatmap_caps_the_cells_of_a_type(sc) -> None:
    figure = heatmap_plot(
        sc, ["g0", "g20", "g40"], "cell_type", max_cells_per_group=20
    ).figure
    tiles = [np.asarray(m.get_array()) for m in _tiles(figure)]
    assert [t.shape for t in tiles] == [(3, 20)] * 3
    assert max(np.abs(t).max() for t in tiles) <= 2.5
    texts = _texts(figure)
    # every type is at the cap: the count is said once, not under every name
    assert "B" in texts and "B (20)" not in texts
    assert "20 cells per group, drawn at random" in texts
    assert "\N{MINUS SIGN}2.5" in _texts(figure)  # a minus as on every other axis
    figure.savefig(io.BytesIO())


def test_heatmap_names_of_many_small_types_stay_apart() -> None:
    n = [300, *[4] * 20]
    of = np.repeat([f"a rather long cell type {i:02}" for i in range(21)], n)
    frame = pl.DataFrame({"g1": np.zeros(len(of)), "cell_type": of})
    figure = heatmap_plot(frame, ["g1"], "cell_type").figure
    assert not _overlapping(figure)


def test_heatmap_blocks_the_genes(sc) -> None:
    grouping = {"g0": "first", "g40": "second", "g1": "first"}
    figure = heatmap_plot(sc, list(grouping), "cell_type", feature_grouping=grouping)
    texts = _texts(figure.figure)
    assert {"first", "second"} <= set(texts)
    # as the block names of the dot plot and violins
    assert texts["first"].get_fontweight() == "normal"
    y = [texts[g].get_window_extent().y0 for g in ("g0", "g1", "g40")]
    assert y == sorted(y, reverse=True)
    assert not _overlapping(figure.figure)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"features": ["g1", "g9"]}, "g9"),
        ({"features": []}, "features"),
        ({"grouping_variable": None}, "grouping_variable"),
        ({"grouping_variable": "nope"}, "nope"),
    ],
)
def test_heatmap_bad_input(cells: pl.DataFrame, kwargs: dict, match: str) -> None:
    given: dict[str, Any] = {
        "features": GENES,
        "grouping_variable": "cell_type",
        **kwargs,
    }
    with pytest.raises(ValueError, match=match):
        heatmap_plot(cells, **given).ax


@pytest.mark.parametrize("plot", [heatmap_plot, stacked_violin_plot])
def test_a_table_without_cells_is_refused(cells: pl.DataFrame, plot) -> None:
    with pytest.raises(ValueError, match="No cells"):
        plot(cells.head(0), GENES, "cell_type").ax


@pytest.mark.parametrize(
    "plot",
    [
        lambda sc: heatmap_plot(sc, ["g0", "nope"], "cell_type"),
        lambda sc: feature_scatter_plot(sc, "g0", "nope"),
    ],
)
def test_a_gene_the_object_lacks_is_named(sc, plot) -> None:
    with pytest.raises(ValueError, match="nope"):
        plot(sc).ax


def _points(ax) -> np.ndarray:
    (dots,) = [c for c in ax.collections if isinstance(c, PathCollection)]
    return np.asarray(dots.get_offsets())


def test_scatter_draws_the_cells_with_either_gene(pair: pl.DataFrame) -> None:
    ax = feature_scatter_plot(pair, "CD14", "LYZ").ax
    assert len(_points(ax)) == 6
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("CD14", "LYZ")
    assert "3 of 8 cells express both" in _texts(ax.figure)
    # the dots on zero are not cut by the axes
    assert ax.get_xlim()[0] < 0 and ax.get_ylim()[0] < 0
    every = feature_scatter_plot(pair, "CD14", "LYZ", remove_zeros=False).ax
    assert len(_points(every)) == 8


def test_scatter_hexagons_count_every_cell(pair: pl.DataFrame) -> None:
    ax = feature_scatter_plot(pair, "a", "b", geom="hex", bins=10).ax
    (hexagons,) = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert np.asarray(hexagons.get_array()).sum() == 6


@pytest.mark.parametrize("geom", ["density", "hex"])
def test_scatter_of_a_silent_pair(
    pair: pl.DataFrame, geom: Literal["density", "hex"]
) -> None:
    silent = pair.with_columns(feature_1=pl.lit(0.0), feature_2=pl.lit(0.0))
    ax = feature_scatter_plot(silent, "a", "b", geom=geom).ax
    assert "0 of 8 cells express both" in _texts(ax.figure)


def test_scatter_bad_input(sc, pair: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="feature_2"):
        feature_scatter_plot(pair.drop("feature_2"), "a", "b").ax
    with pytest.raises(ValueError, match="needed"):
        feature_scatter_plot(sc).ax


def test_both_go_into_a_panel(sc) -> None:
    figure = bp.panel(
        heatmap_plot(sc, ["g0", "g20"], "cell_type"),
        feature_scatter_plot(sc, "g0", "g20"),
    ).figure
    assert not _overlapping(figure)
    figure.savefig(io.BytesIO())


def test_scatter_with_one_density_has_no_key(pair: pl.DataFrame) -> None:
    two = pair.filter(pl.col("cell_id").is_in(["c2", "c3"]))
    assert "density" not in _texts(feature_scatter_plot(two, "a", "b").figure)


@pytest.mark.parametrize("top", [0.6, 25.8887])
def test_heatmap_key_numbers_stay_apart(cells: pl.DataFrame, top: float) -> None:
    frame = cells.with_columns(g1=pl.col("g1").abs() * top / 2)
    figure = heatmap_plot(frame, GENES, "cell_type", scale=False).figure
    assert not _overlapping(figure)


def test_heatmap_refuses_raw_values_as_z_scores(cells: pl.DataFrame) -> None:
    raw = cells.with_columns(g1=pl.col("g1").abs() * 3)
    with pytest.raises(ValueError, match="scale=False"):
        heatmap_plot(raw, GENES, "cell_type").ax


def test_scatter_draws_a_lone_cell(pair: pl.DataFrame) -> None:
    ax = feature_scatter_plot(pair.filter(cell_id="c7"), "a", "b").ax
    (dots,) = ax.collections
    assert np.isfinite(np.asarray(dots.get_array())).all()


def test_hexagon_key_names_the_fullest(pair: pl.DataFrame) -> None:
    thrice = pl.concat([pair, pair.filter(cell_id="c4"), pair.filter(cell_id="c4")])
    texts = _texts(feature_scatter_plot(thrice, "a", "b", geom="hex").figure)
    assert "cells per\nhexagon" in texts
    bar = feature_scatter_plot(thrice, "a", "b", geom="hex").ax.child_axes[0]
    bar.figure.canvas.draw()
    assert [t.get_text() for t in bar.get_yticklabels()] == ["1", "3"]
    # one cell in every hexagon: nothing to key
    assert "cells per\nhexagon" not in _texts(
        feature_scatter_plot(pair, "a", "b", geom="hex").figure
    )


@pytest.mark.parametrize(
    "types",
    [
        [
            "CD4 T",
            "CD8 T",
            "NK",
            "B cell",
            "CD14 mono",
            "CD16 mono",
            "DC",
            "Megakaryocyte",
        ],
        [f"CD4 positive memory T cell {i}" for i in range(4)],
    ],
)
def test_heatmap_names_lie_flat_in_two_lines_where_they_fit(types: list[str]) -> None:
    of = np.repeat(types, 200)
    frame = pl.DataFrame({"g1": np.zeros(len(of)), "cell_type": of})
    figure = heatmap_plot(frame, ["g1"], "cell_type", group_order=types).figure
    names = [t for s, t in _texts(figure).items() if "(200)" in s]
    assert len(names) == len(types)
    assert all(t.get_rotation() == 0 and "\n" in t.get_text() for t in names)
    assert not _overlapping(figure)
    assert all(t.get_window_extent().x1 <= figure.bbox.x1 for t in names)


@pytest.mark.parametrize("name", ["M" * 40, "LONG_NONCODING_RNA_ANTISENSE_GENE_NAME_1"])
def test_scatter_long_gene_names_stay_on_the_page(
    pair: pl.DataFrame, name: str
) -> None:
    figure = feature_scatter_plot(pair, name, name).figure
    figure.canvas.draw()
    page = figure.bbox
    for label in (figure.axes[0].xaxis.label, figure.axes[0].yaxis.label):
        box = label.get_window_extent()
        assert box.x0 >= page.x0 and box.x1 <= page.x1
        assert box.y0 >= page.y0 and box.y1 <= page.y1
        assert label.get_text().replace("\n", "") == name


def test_heatmap_names_fit_a_smaller_figure() -> None:
    types = ["Megakaryocyte", "CD14 mono", "CD16 mono", "B cell", "CD4 T", "CD8 T"]
    frame = pl.DataFrame(
        {"g1": np.zeros(1200), "cell_type": np.repeat(types, 200)},
    )
    figure = heatmap_plot(frame, ["g1"], "cell_type").size(3.5, 2.0).figure
    assert not _overlapping(figure)


def test_heatmap_keeps_the_counts_when_a_type_is_under_the_cap() -> None:
    of = np.repeat(["a", "b"], [30, 5])
    frame = pl.DataFrame({"g1": np.zeros(35), "cell_type": of})
    plot = heatmap_plot(frame, ["g1"], "cell_type", max_cells_per_group=10)
    texts = _texts(plot.figure)
    assert {"a (10)", "b (5)", "at most 10 cells per group, drawn at random"} <= set(
        texts
    )


@pytest.fixture
def donors() -> pl.DataFrame:
    """Two types in three donors per condition; donor d2 has three B cells."""
    rows = [
        (kind, donor, state, 5.0 * (state == "stim") + i % 2, float(kind == "B"))
        for kind in ("B", "T")
        for state in ("stim", "ctrl")
        for donor in ("d10", "d2", "d1")
        for i in range(3 if (kind, donor) == ("B", "d2") else 12)
    ]
    names = ["cell_type", "donor", "condition", "g1", "g2"]
    return pl.DataFrame(rows, schema=names, orient="row")


def test_heatmap_of_sample_means_has_a_column_per_sample(donors: pl.DataFrame) -> None:
    plot = heatmap_plot(
        donors, None, "cell_type", average_by="donor", annotation="condition"
    )
    b, t = (np.asarray(m.get_array()) for m in _tiles(plot.figure))
    assert b.shape == t.shape == (2, 6)  # d2 keeps its column among the B cells
    both = np.ma.masked_invalid(np.hstack([b, t])).compressed().reshape(2, -1)
    assert both.mean(axis=1) == pytest.approx([0, 0])
    assert both.std(axis=1, ddof=1) == pytest.approx([1, 1])
    assert (np.sign(t[0]) == [-1, -1, -1, 1, 1, 1]).all()  # ctrl, then stim
    texts = [x.get_text() for x in plot.figure.findobj(Text)]
    assert {"condition", "ctrl", "stim", "B", "T"} <= set(texts)
    with pytest.raises(ValueError, match="10 cells"):
        heatmap_plot(donors.head(6), ["g1"], "cell_type", average_by="donor").ax
    with pytest.raises(ValueError, match="nope"):
        heatmap_plot(donors, ["g1"], "cell_type", annotation="nope").ax


def test_heatmap_orders_the_cells_of_a_type_by_its_genes(donors: pl.DataFrame) -> None:
    kwargs: dict[str, Any] = {"max_cells_per_group": None, "scale": False}
    figure = heatmap_plot(donors, ["g1"], "cell_type", **kwargs).figure
    t = np.asarray(_tiles(figure)[1].get_array())
    assert (np.diff(t[0]) <= 0).all()
    figure = heatmap_plot(
        donors, ["g1"], "cell_type", annotation="condition", **kwargs
    ).figure
    t = np.asarray(_tiles(figure)[1].get_array())
    half = t.shape[1] // 2
    assert t[0, :half].max() < t[0, half:].min()  # ctrl first
    assert (np.diff(t[0, half:]) <= 0).all()


def test_scatter_colour_peaks_where_the_cells_crowd() -> None:
    # a pile of cells at one corner and a thin, even spread away from it
    spread = [(x, y) for x in np.linspace(3, 8, 9) for y in np.linspace(3, 8, 9)]
    xs, ys = zip(*[(1.0, 0.1)] * 30, *spread, strict=True)
    cells = pl.DataFrame(
        {"cell_id": [str(i) for i in range(len(xs))], "feature_1": xs, "feature_2": ys}
    )
    ax = feature_scatter_plot(cells).ax
    (points,) = [c for c in ax.collections if isinstance(c, PathCollection)]
    at = np.asarray(points.get_offsets())
    shade = np.asarray(cast(Any, points).get_array())
    np.testing.assert_allclose(at[np.argmax(shade)], [1.0, 0.1])


def test_heatmap_of_sample_means_names_the_types_left_out(
    donors: pl.DataFrame,
) -> None:
    few = donors.head(3).with_columns(cell_type=pl.lit("platelet"))
    plot = heatmap_plot(
        pl.concat([donors, few]), ["g1"], "cell_type", average_by="donor"
    )
    note = "one column per donor, the mean of its cells; dotted: fewer than 10 cells"
    assert f"{note}; none for platelet" in _texts(plot.figure)
    whole = donors.filter(pl.col("donor") != "d2")  # nothing is blank then
    assert "one column per donor with at least 10 cells, their mean" in _texts(
        heatmap_plot(whole, ["g1"], "cell_type", average_by="donor").figure
    )


@pytest.mark.parametrize(
    ("genes", "style"), [(["comp_1", "comp_2"], "normal"), (GENES, "italic")]
)
def test_heatmap_sets_only_genes_in_italic(
    cells: pl.DataFrame, genes: list[str], style: str
) -> None:
    frame = cells.rename(dict(zip(GENES, genes, strict=True)))
    labels = dict(zip(genes, ["first", "second"], strict=True))
    figure = heatmap_plot(frame, genes, "cell_type", feature_labels=labels).figure
    assert _texts(figure)["first"].get_fontstyle() == style


@pytest.mark.parametrize("scale", [True, False])
def test_heatmap_leaves_a_sample_of_few_cells_blank(
    donors: pl.DataFrame, scale: bool
) -> None:
    plot = heatmap_plot(
        donors,
        ["g1"],
        "cell_type",
        average_by="donor",
        annotation="condition",
        scale=scale,
    )
    b, t = _tiles(plot.figure)
    # ctrl then stim, and d1, d2, d10 inside each
    blank = np.ma.getmaskarray(np.ma.asarray(b.get_array()))[0]
    assert blank.tolist() == [False, True, False] * 2
    assert not np.ma.getmaskarray(np.ma.asarray(t.get_array())).any()
    assert to_hex(tuple(b.get_cmap().get_bad())) == "#ffffff"
    lines = cast(Any, b.axes).lines
    assert [line.get_xdata()[0] for line in lines] == [1.5, 4.5]
    assert not cast(Any, t.axes).lines


def test_heatmap_still_refuses_a_sample_without_values(donors: pl.DataFrame) -> None:
    gap = donors.with_columns(g1=pl.when(pl.col("donor") != "d1").then(pl.col("g1")))
    with pytest.raises(ValueError, match="Missing or infinite"):
        heatmap_plot(gap, ["g1"], "cell_type", average_by="donor").ax


def test_scatter_folds_the_count_line_of_a_narrow_plot(pair: pl.DataFrame) -> None:
    figure = Figure(figsize=(1, 1))
    ax = figure.subplots()
    feature_scatter_plot(pair.sample(80_000, with_replacement=True, seed=0), ax=ax)
    assert any("of 80,000 cells express\nboth" in t for t in _texts(figure))


@pytest.fixture
def typed(pair: pl.DataFrame) -> pl.DataFrame:
    """The B cells are the two silent ones, so none of them is drawn."""
    kinds = ["B cell", "B cell", "NK", "CD4 T", "NK", "NK", "CD4 T", "NK"]
    return pair.with_columns(cell_type=pl.Series(kinds))


def test_scatter_colours_the_points_by_cell_type(typed: pl.DataFrame) -> None:
    lineages = {"T and NK": ["NK", "CD4 T"], "B": ["B cell"]}
    ax = feature_scatter_plot(
        typed, "a", "b", colour_by="cell_type", lineages=lineages
    ).ax
    (dots,) = ax.collections
    assert len(_points(ax)) == 6 and dots.get_rasterized()
    assert dots.get_sizes().tolist() == [4]
    shades = lineage_colours(lineages)
    at = [tuple(p) for p in _points(ax)]
    faces = [to_hex(c) for c in dots.get_facecolors()]
    assert faces[at.index((0.0, 1.0))] == shades["CD4 T"]
    legend = ax.get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["NK (4)", "CD4 T (2)"]
    assert not ax.child_axes  # no density bar
    assert not _overlapping(ax.figure)
    page = ax.figure.bbox
    assert legend.get_window_extent().x1 <= page.x1


def test_scatter_colour_by_of_an_object(sc) -> None:
    ax = feature_scatter_plot(sc, "g0", "g20", colour_by="cell_type").ax
    legend = ax.get_legend()
    assert legend is not None
    assert [t.get_text().split()[0] for t in legend.get_texts()] == ["B", "Mono", "T"]


def test_scatter_colour_by_bad_input(typed: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="hex"):
        feature_scatter_plot(typed, "a", "b", colour_by="cell_type", geom="hex").ax
    with pytest.raises(ValueError, match="nope"):
        feature_scatter_plot(typed, "a", "b", colour_by="nope").ax


def test_heatmap_names_of_a_hundred_genes_stay_apart(donors: pl.DataFrame) -> None:
    genes = [f"GENE{i}" for i in range(100)]
    frame = donors.with_columns(pl.col("g1").alias(g) for g in genes)
    kwargs: dict[str, Any] = {"average_by": "donor", "show_feature_labels": True}
    figure = heatmap_plot(frame, genes, "cell_type", **kwargs).figure
    texts = _texts(figure)
    rows = [texts[g].get_window_extent().y0 * 72 / figure.dpi for g in genes]
    assert np.max(np.diff(rows)) < -5  # points, of letters of 6 points


def test_heatmap_of_an_object_takes_a_whole_number_to_clip_at(sc) -> None:
    plot = heatmap_plot(sc, ["g0", "g20"], "cell_type", clip=2)
    assert all(np.asarray(m.get_array()).max() <= 2 for m in _tiles(plot.figure))


def test_heatmap_of_unscaled_values_below_zero(cells: pl.DataFrame) -> None:
    frame = cells.with_columns(g1=pl.Series([-3.0, 3.0, 0.0, 1.0, -1.0, 2.0]))
    plot = heatmap_plot(frame, ["g1"], "cell_type", scale=False)
    assert {m.get_clim() for m in _tiles(plot.figure)} == {(-3.0, 3.0)}


def test_heatmap_sample_as_its_own_annotation(sc) -> None:
    plot = heatmap_plot(
        sc, ["g0"], "cell_type", average_by="sample", annotation="sample"
    )
    assert _tiles(plot.figure)


def test_heatmap_of_a_frame_takes_no_text_column_as_a_gene(
    cells: pl.DataFrame,
) -> None:
    frame = cells.with_columns(condition=pl.lit("x"))
    plot = heatmap_plot(frame, None, "cell_type", scale=False)
    assert np.asarray(_tiles(plot.figure)[0].get_array()).shape[0] == 2


def test_heatmap_key_says_what_the_number_is(cells: pl.DataFrame) -> None:
    plot = heatmap_plot(cells, GENES, "cell_type", scale=False, value="weight")
    said = _texts(plot.figure)
    assert "weight" in said and "expression" not in said
