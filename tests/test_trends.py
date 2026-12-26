import io

import bixverse as bv
import numpy as np
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.text import Text

from bixverse_plots.look import GREY, INK, lineage_colours
from bixverse_plots.pl import gene_trend_plot, program_plot

pytestmark = pytest.mark.usefixtures("nature")


def _shown(figure: Figure) -> list[Text]:
    """The texts that are drawn: ticks outside the limits keep a label."""
    figure.canvas.draw()
    hidden = set()
    for ax in figure.axes:
        for axis in (ax.xaxis, ax.yaxis):
            on = axis._update_ticks() if ax.axison else []  # ty: ignore
            drawn = {tick.label1 for tick in on}
            ticks = [*axis.majorTicks, *axis.minorTicks]
            hidden |= {t for k in ticks for t in (k.label1, k.label2) if t not in drawn}
    return [
        t
        for t in figure.findobj(Text)
        if t not in hidden and t.get_visible() and t.get_text()
    ]


def _figure(ax: Axes) -> Figure:
    figure = ax.get_figure(root=True)
    assert isinstance(figure, Figure)
    return figure


def _texts(ax: Axes) -> dict[str, Text]:
    return {t.get_text(): t for t in _shown(_figure(ax))}


def _nothing_touches(ax: Axes) -> None:
    figure = _figure(ax)
    boxes = [(t.get_text(), t.get_window_extent()) for t in _shown(figure)]
    touching = [
        (a, b)
        for i, (a, x) in enumerate(boxes)
        for b, y in boxes[i + 1 :]
        if x.overlaps(y)
    ]
    assert not touching
    figure.savefig(io.BytesIO())


@pytest.fixture
def trends() -> pl.DataFrame:
    """The frame of `bv.traj.run_gene_trends(...).trends`."""
    grid = np.linspace(0, 1, 50)
    rows = [
        pl.DataFrame(
            {"branch": branch, "pseudotime": grid, "gene": gene, "expression": k * grid}
        )
        for branch, slope in (("Mono", 1.0), ("Ery", 2.0))
        for gene, k in (("g1", slope), ("g2", -slope), ("g3", 3 * slope))
    ]
    return pl.concat(rows).with_columns(
        pl.col("branch").cast(pl.Enum(["Mono", "Ery"])),
        pl.col("gene").cast(pl.Enum(["g1", "g2", "g3"])),
    )


def test_one_panel_per_gene_and_one_line_per_branch(trends: pl.DataFrame) -> None:
    axes = gene_trend_plot(trends, ["g3", "g1"]).ax
    assert [a.get_title() for a in axes] == ["g3", "g1"]
    assert [a.title.get_fontstyle() for a in axes] == ["italic"] * 2
    for ax, k in zip(axes, (3, 1), strict=True):
        ends = [float(np.asarray(line.get_ydata())[-1]) for line in ax.lines]
        assert ends == pytest.approx([k * 1.0, k * 2.0])  # Mono, then Ery
    assert {
        "Mono",
        "Ery",
        "Pseudotime",
        "Expression",
    } <= set(_texts(axes[0]))
    _nothing_touches(axes[0])
    assert len(gene_trend_plot(trends).ax) == 3
    with pytest.raises(ValueError, match="g9"):
        gene_trend_plot(trends, ["g9"]).ax


@pytest.fixture
def weights() -> pl.DataFrame:
    """The frame of `bv.nmf.get_w`."""
    return pl.DataFrame(
        {
            "gene_id": ["a", "b", "c", "d"],
            "comp_01": [0.1, 3.0, 2.0, 0.0],
            "comp_02": [5.0, 0.0, 1.0, 4.0],
        }
    )


def test_lollipops_rank_the_top_genes_of_each_programme(
    weights: pl.DataFrame,
) -> None:
    axes = program_plot(weights, n_genes=2).ax
    assert [a.get_title() for a in axes] == ["Programme 1", "Programme 2"]
    for ax, names, values in zip(
        axes, (["b", "c"], ["a", "d"]), ([3, 2], [5, 4]), strict=True
    ):
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == names
        assert ax.yaxis_inverted()  # the first is on top
        (stems,) = [c for c in ax.collections if isinstance(c, LineCollection)]
        assert [s[1][0] for s in stems.get_segments()] == pytest.approx(values)
        assert ax.get_yticklabels()[0].get_fontstyle() == "italic"
    _nothing_touches(axes[0])
    with pytest.raises(ValueError, match="gene_id"):
        program_plot(weights.drop("gene_id")).ax


def _inside(ax: Axes) -> None:
    """Every text is on the page: saving does not grow to fit."""
    figure = _figure(ax)
    page = figure.bbox
    for text in _shown(figure):
        box = text.get_window_extent()
        assert box.x0 >= page.x0 - 1 and box.x1 <= page.x1 + 1, text.get_text()
        assert box.y0 >= page.y0 - 1 and box.y1 <= page.y1 + 1, text.get_text()


def test_trend_lines_end_in_a_mark_and_say_what_was_fitted(
    trends: pl.DataFrame,
) -> None:
    res = bv.traj.GeneTrendsRes(
        trends=trends,
        branch_cells={},
        branches=("Mono", "Ery"),
        params={"use_magic": False},
        run_info={"n_cells": {"Mono": 1200, "Ery": 30}},
    )
    axes = gene_trend_plot(res, ["g1"], feature_labels={"g1": "Gata1"}).ax
    assert axes[0].get_title() == "Gata1"
    texts = set(_texts(axes[0]))
    assert {
        "Mono (1,200 cells)",
        "Ery (30 cells)",
        "Normalised expression",
    } <= texts
    ends = [
        c.get_offsets()[0].tolist()
        for c in axes[0].collections
        if isinstance(c, PathCollection)
    ]
    assert ends == [[1.0, 1.0], [1.0, 2.0]]
    _nothing_touches(axes[0])
    _inside(axes[0])


def test_trend_branches_take_the_colours_of_their_lineages(
    trends: pl.DataFrame,
) -> None:
    lineages = {"Red": ["Ery"], "White": ["Mono"]}
    axes = gene_trend_plot(trends, lineages=lineages).ax
    colour = lineage_colours(lineages)
    assert [to_hex(line.get_color()) for line in axes[0].lines[:2]] == [
        colour["Ery"],
        colour["Mono"],
    ]


def test_a_gene_nobody_expresses_stays_at_zero(trends: pl.DataFrame) -> None:
    flat = trends.with_columns(expression=pl.lit(0.0))
    ax = gene_trend_plot(flat, ["g1"]).ax[0]
    low, high = ax.get_ylim()
    assert -0.2 < low < 0 and high >= 1
    _inside(ax)


def test_programmes_read_as_names_and_genes_lose_their_ensembl_id() -> None:
    frame = pl.DataFrame(
        {
            "gene_id": [
                "CCL5_ENSG00000161570",
                "X_ENSG00000000001",
                "X_ENSG00000000002",
            ],
            **{f"comp_{i:02d}": [3.0, 2.0, 1.0] for i in range(1, 7)},
        }
    )
    axes = program_plot(frame).ax
    assert [a.get_title() for a in axes][:2] == ["Programme 1", "Programme 2"]
    assert [t.get_text() for t in axes[0].get_yticklabels()] == [
        "CCL5",
        "X_ENSG00000000001",  # two genes are called X
        "X_ENSG00000000002",
    ]
    rows = {a.get_subplotspec().get_geometry()[:2] for a in axes}
    assert rows == {(2, 3)}  # six programmes leave no gap
    _nothing_touches(axes[0])
    _inside(axes[0])

    renamed = program_plot(
        frame,
        feature_labels={"CCL5_ENSG00000161570": "Ccl5"},
        titles={"comp_01": "IFN"},
    ).ax
    assert renamed[0].get_title() == "IFN"
    assert renamed[0].get_yticklabels()[0].get_text() == "Ccl5"


def test_trend_gaps_are_left_out(trends: pl.DataFrame) -> None:
    gappy = trends.with_columns(
        expression=pl.when(pl.col("gene") == "g1")
        .then(float("nan"))
        .otherwise("expression")
    )
    empty, full = gene_trend_plot(gappy, ["g1", "g3"]).ax
    assert not empty.lines[0].get_ydata().size
    assert np.asarray(full.lines[0].get_ydata())[-1] == pytest.approx(3)
    with pytest.raises(ValueError, match="no finite"):
        gene_trend_plot(trends.clear()).ax


def test_many_long_branches_leave_the_panels_clear() -> None:
    grid = np.linspace(0, 1, 5)
    frame = pl.concat(
        pl.DataFrame(
            {
                "branch": f"a branch with a rather long name {i:02d}",
                "gene": "g1",
                "pseudotime": grid,
                "expression": grid,
            }
        )
        for i in range(24)
    )
    ax = gene_trend_plot(frame).ax[0]
    figure = _figure(ax)
    figure.canvas.draw()
    (legend,) = figure.legends
    assert legend.get_window_extent().y0 >= ax.title.get_window_extent().y1
    assert ax.get_window_extent().height > 0.8 * figure.dpi
    _inside(ax)


def test_trend_panels_drop_ensembl_ids_too(trends: pl.DataFrame) -> None:
    named = trends.with_columns(
        gene=pl.col("gene").cast(pl.String).replace("g1", "CCL5_ENSG00000161570")
    )
    axes = gene_trend_plot(named).ax
    assert axes[0].get_title() == "CCL5"


@pytest.mark.parametrize("n", [0, -3])
def test_programmes_need_at_least_one_gene(weights: pl.DataFrame, n: int) -> None:
    with pytest.raises(ValueError, match="n_genes"):
        program_plot(weights, n_genes=n).ax


def test_weights_that_are_not_numbers_are_left_out() -> None:
    frame = pl.DataFrame(
        {"gene_id": ["a", "b", "c"], "comp_01": [float("nan"), 1.0, 2.0]}
    ).with_columns(comp_02=pl.lit(None, dtype=pl.Float64))
    first, second = program_plot(frame).ax
    assert [t.get_text() for t in first.get_yticklabels()] == ["c", "b"]
    assert not second.get_yticklabels()


def test_long_gene_names_keep_the_programmes_apart() -> None:
    frame = pl.DataFrame(
        {
            "gene_id": [
                f"gene with a forty character long name {i:02d}" for i in range(12)
            ],
            **{f"comp_{i:02d}": np.linspace(1, 0, 12) for i in range(1, 7)},
        }
    )
    ax = program_plot(frame).ax[0]
    _nothing_touches(ax)
    _inside(ax)


def test_programmes_are_all_one_colour_which_no_cell_type_has(
    weights: pl.DataFrame,
) -> None:
    axes = program_plot(weights, n_genes=2).ax
    drawn = {to_hex(line.get_color()) for ax in axes for line in ax.lines}
    assert drawn == {INK}  # no gene is in two programmes here
    assert not _figure(axes[0]).legends


def test_branches_differ_by_line_style_as_well_as_colour(trends: pl.DataFrame) -> None:
    ax = gene_trend_plot(trends, ["g1"]).ax[0]
    styles = [line.get_linestyle() for line in ax.lines]
    assert len(set(styles)) == len(styles) == 2
    (legend,) = _figure(ax).legends
    assert [line.get_linestyle() for line in legend.get_lines()] == styles


def test_genes_of_more_than_one_programme_recede_and_the_key_says_so() -> None:
    frame = pl.DataFrame(
        {
            "gene_id": ["shared", "a", "b"],
            "comp_01": [3.0, 2.0, 0.0],
            "comp_02": [3.0, 0.0, 2.0],
        }
    )
    axes = program_plot(frame, n_genes=2).ax
    for ax in axes:
        first, second = ax.get_yticklabels()
        assert (to_hex(first.get_color()), to_hex(second.get_color())) == (GREY, INK)
        dot = {
            float(line.get_ydata()[0]): to_hex(line.get_color()) for line in ax.lines
        }
        assert dot[1.0] == INK  # its own gene, in the second row
        assert dot[0.0] == GREY
        # open, so that the two kinds differ by shape and not by lightness alone
        fill = {float(m.get_ydata()[0]): m.get_markerfacecolor() for m in ax.lines}
        assert to_hex(fill[0.0]) == "#ffffff" and to_hex(fill[1.0]) == INK
    (legend,) = _figure(axes[0]).legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "In this top 2 only",
        "Also in another top 2",
    ]
    _nothing_touches(axes[0])
    _inside(axes[0])


def test_programmes_that_share_every_gene_are_drawn_as_usual() -> None:
    frame = pl.DataFrame(
        {"gene_id": ["a", "b"], "comp_01": [3.0, 2.0], "comp_02": [2.0, 3.0]}
    )
    axes = program_plot(frame).ax
    assert {to_hex(line.get_color()) for ax in axes for line in ax.lines} == {INK}
    names = [t for ax in axes for t in ax.get_yticklabels()]
    assert {to_hex(t.get_color()) for t in names} == {INK}
    assert not _figure(axes[0]).legends  # nothing to tell apart


def test_genes_with_numbers_for_ids_are_not_a_programme() -> None:
    weights = pl.DataFrame({"gene_id": [7157, 672], "comp_01": [0.2, 0.9]})
    (ax,) = program_plot(weights).ax
    assert [t.get_text() for t in ax.get_yticklabels()] == ["672", "7157"]


@pytest.mark.parametrize("width", [None, 3.5, 2])
def test_a_legend_of_long_branch_names_stays_inside(trends, width) -> None:
    long = "{} progenitor and precursor lineage of the bone marrow (1,361 cells)"
    names = {b: long.format(b) for b in ("Mono", "Ery")}
    frame = trends.with_columns(pl.col("branch").cast(pl.String).replace(names))
    genes = "g1" if width is None else ["g1", "g2", "g3"]
    plot = gene_trend_plot(frame, genes)
    figure = _figure((plot if width is None else plot.size(width)).ax[0])
    figure.canvas.draw()
    (legend,) = figure.legends
    box = legend.get_window_extent()
    assert box.x0 >= 0 and box.x1 <= figure.bbox.x1
