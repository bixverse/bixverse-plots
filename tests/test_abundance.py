import dataclasses
import io

import bixverse as bv
import numpy as np
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from bixverse_plots import lineage_colours
from bixverse_plots.look import DOWN, HAIR, UP
from bixverse_plots.pl import (
    abundance_plot,
    composition_plot,
    milo_nhood_plot,
    milo_violin_plot,
)

pytestmark = pytest.mark.usefixtures("nature")

LINEAGES = {"Lymphoid": ["T", "B"], "Myeloid": ["Mono", "DC"]}
N = 480


def _strings(ax: Axes) -> list[str]:
    ax.figure.canvas.draw()
    return [t.get_text() for t in [*ax.texts, *ax.get_yticklabels()] if t.get_text()]


def _rail(ax: Axes) -> list[str]:
    """The colour strip, top to bottom."""
    strip = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_width() == 3]
    return [to_hex(p.get_facecolor()) for p in sorted(strip, key=lambda p: p.get_y())]


def _names(ax: Axes) -> list[str]:
    ticks = zip(ax.get_yticks(), ax.get_yticklabels(), strict=True)
    return [t.get_text() for _, t in sorted(ticks, key=lambda k: float(k[0]))]


def test_abundance_ranks_by_lineage_with_the_counts(sc) -> None:
    ax = abundance_plot(sc, "cell_type", lineages=LINEAGES).ax
    counts = dict(sc.obs()["cell_type"].value_counts().iter_rows())
    assert _names(ax) == ["T", "B", "Mono"]
    # the counts stand in a column of their own, on the rows
    column = {t.get_position()[1]: t.get_text() for t in ax.texts}
    assert [column[y] for y in sorted(ax.get_yticks())] == [
        f"{counts[t]:,}" for t in ("T", "B", "Mono")
    ]
    assert "Cells" in column.values()
    colours = lineage_colours(LINEAGES)
    assert _rail(ax) == [colours[t] for t in ("T", "B", "Mono")]
    tips = [line.get_xdata()[-1] for line in ax.lines if len(line.get_xdata()) == 1]
    assert sorted(tips) == sorted(counts.values())
    # a length on a log axis is no amount, so the line to a dot has no colour
    assert {line.get_color() for line in ax.lines if len(line.get_xdata()) == 2} == {
        HAIR
    }
    with pytest.raises(ValueError, match="In no lineage"):
        abundance_plot(sc, "cell_type", lineages={"a": ["T"]}).ax


def test_milo_colours_only_what_is_significant(sc, milo) -> None:
    ax = milo_nhood_plot(sc, milo, embedding="pca").ax
    info = milo.nhoods_info
    hits = info.filter(pl.col("SpatialFDR") < 0.1).height
    assert 0 < hits < info.height
    drawn = [len(c.get_offsets()) for c in ax.collections]
    assert drawn == [N, info.height - hits, hits]
    text = f"{hits:,} of {info.height:,} neighbourhoods at spatial FDR ≤ 0.1"
    assert text in _strings(ax)


def test_milo_counts_line_up_with_the_cell_types(sc, milo) -> None:
    ax = milo_violin_plot(milo, lineages=LINEAGES).ax
    assert ax.get_xlabel() == r"log$_2$ fold change"
    present = [t for t in ("T", "B", "Mono")]
    assert _names(ax) == present
    texts = [t for t in ax.texts if t.get_position()[0] > 0]
    for column, wanted in enumerate(("tested", "down", "up"), 1):
        for name, y in zip(present, sorted(ax.get_yticks()), strict=True):
            rows = milo.nhoods_info.filter(pl.col("majority_celltype") == name)
            hit = rows.filter(pl.col("SpatialFDR") < 0.1)["logFC"]
            n = {
                "tested": rows.height,
                "down": (hit < 0).sum(),
                "up": (hit > 0).sum(),
            }[wanted]
            assert (28 * column, y) in [t.get_position() for t in texts]
            (cell,) = [t for t in texts if t.get_position() == (28 * column, y)]
            assert cell.get_text() == f"{n:,}"
    bare = bv.de.MiloR(
        milo.nhoods,
        milo.sample_counts,
        milo.samples,
        milo.spatial_dist,
        milo.nhood_overlap,
        milo.params,
        milo.nhoods_info.drop("majority_celltype"),
    )
    with pytest.raises(ValueError, match="add_nhoods_info"):
        milo_violin_plot(bare).ax


def test_composition_puts_the_bars_of_a_donor_side_by_side() -> None:
    obs = pl.DataFrame(
        {
            "sample": ["d1c"] * 4 + ["d1s"] * 4 + ["d2c"] * 4,
            "donor": ["d1"] * 8 + ["d2"] * 4,
            "condition": ["ctrl"] * 4 + ["stim"] * 4 + ["ctrl"] * 4,
            "cell_type": ["T", "T", "T", "B"] * 3,
        }
    )
    ax = composition_plot(
        obs,
        "cell_type",
        "sample",
        condition="condition",
        id="donor",
        lineages=LINEAGES,
    ).ax
    assert [t.get_text() for t in ax.get_xticklabels()] == ["d1", "d2"]
    xs = sorted({round(p.get_x() + p.get_width() / 2, 3) for p in ax.patches})
    assert xs[1] - xs[0] < xs[2] - xs[1]
    assert _strings(ax).count("ctrl\n4") == 2
    with pytest.raises(ValueError, match="condition"):
        composition_plot(obs, "cell_type", "sample", id="donor").ax


PALETTE = ["#579cb5", "#776da4"]


def _shown(figure: Figure) -> list[Text]:
    """The texts that are drawn: ticks outside the limits keep a label."""
    figure.canvas.draw()
    hidden = set()
    for ax in figure.findobj(Axes):  # inset axes too
        for axis in (ax.xaxis, ax.yaxis):
            ticked = axis._update_ticks() if ax.axison else []  # ty: ignore
            drawn = {tick.label1 for tick in ticked}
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
def obs() -> pl.DataFrame:
    """s1, s2 are ctrl with 3 T : 1 B; s3 is stim with 1 T : 1 B."""
    return pl.DataFrame(
        {
            "sample": ["s3"] * 40 + ["s1"] * 40 + ["s2"] * 20,
            "cell_type": ["T", "B"] * 20 + ["T", "T", "T", "B"] * 15,
            "condition": pl.Series(
                ["stim"] * 40 + ["ctrl"] * 60, dtype=pl.Enum(["ctrl", "stim"])
            ),
        }
    )


def _segments(ax: Axes) -> dict[tuple[float, str], float]:
    """(bar position, colour) to height."""
    return {
        (round(p.get_x() + p.get_width() / 2, 3), to_hex(p.get_facecolor())): float(
            p.get_height()
        )
        for p in ax.patches
        if isinstance(p, Rectangle)
    }


def test_composition_is_percent_per_sample_grouped_by_condition(
    obs: pl.DataFrame,
) -> None:
    ax = composition_plot(obs, "cell_type", "sample", condition="condition").ax
    heights = _segments(ax)
    xs = sorted({x for x, _ in heights})
    samples = [t.get_text() for t in ax.get_xticklabels()]
    assert samples == ["s1", "s2", "s3"]  # ctrl before stim
    assert xs[2] - xs[1] > xs[1] - xs[0]  # a gap between the conditions
    b, t = PALETTE  # sorted levels, as in the embedding
    assert [heights[x, t] for x in xs] == pytest.approx([75, 75, 50])
    assert [heights[x, b] for x in xs] == pytest.approx([25, 25, 50])
    shown = _texts(ax)
    assert {"40", "20", "ctrl", "stim", "B", "T"} <= set(shown)  # n above each bar
    _nothing_touches(ax)


def test_composition_without_condition_and_bad_input(obs: pl.DataFrame) -> None:
    ax = composition_plot(obs, "cell_type", "sample").ax
    assert [t.get_text() for t in ax.get_xticklabels()] == ["s1", "s2", "s3"]
    with pytest.raises(ValueError, match="nope"):
        composition_plot(obs, "nope", "sample").ax
    mixed = obs.with_columns(sample=pl.lit("s1"))
    with pytest.raises(ValueError, match="more than one"):
        composition_plot(mixed, "cell_type", "sample", condition="condition").ax


def _cohort(samples: int, types: int = 3, name: str = "S{}") -> pl.DataFrame:
    """Two conditions, `samples / 2` donors, every type in every sample."""
    half = samples // 2
    of = [i for i in range(samples) for _ in range(types * 4)]
    return pl.DataFrame(
        {
            "sample": [name.format(i + 1) for i in of],
            "donor": [f"{100 + i % half}" for i in of],
            "condition": ["ctrl" if i < half else "stim" for i in of],
            "cell_type": [f"Type {j % types}" for j in range(len(of))],
        }
    )


def _inside(ax: Axes) -> None:
    figure = _figure(ax)
    shown = _shown(figure)
    page = figure.bbox
    out = [
        t.get_text()
        for t in shown
        if (box := t.get_window_extent()).x0 < page.x0 - 1
        or box.x1 > page.x1 + 1
        or box.y0 < page.y0 - 1
        or box.y1 > page.y1 + 1
    ]
    assert not out


def test_composition_orders_numbers_as_numbers() -> None:
    obs = pl.DataFrame(
        {
            "sample": ["s10", "s2", "s1"],
            "donor": ["1015", "107", "101"],
            "condition": ["ctrl"] * 3,
            "cell_type": ["T"] * 3,
        }
    )
    ax = composition_plot(obs, "cell_type", "sample").ax
    assert [t.get_text() for t in ax.get_xticklabels()] == ["s1", "s2", "s10"]
    ax = composition_plot(
        obs, "cell_type", "sample", condition="condition", id="donor"
    ).ax
    assert [t.get_text() for t in ax.get_xticklabels()] == ["101", "107", "1015"]
    assert not ax.spines["bottom"].get_visible()  # no line past the bars


@pytest.mark.parametrize(
    "grouping",
    [{}, {"condition": "condition"}, {"condition": "condition", "id": "donor"}],
)
def test_composition_of_thirty_samples_fits_a_page(grouping) -> None:
    plot = composition_plot(_cohort(30), "cell_type", "sample", **grouping)
    ax = plot.ax
    assert plot.figure.get_figwidth() <= 7.2
    _inside(ax)
    _nothing_touches(ax)


def test_composition_keeps_many_long_names_on_the_page() -> None:
    obs = _cohort(30, 24, "Patient_{}_biopsy_replicate").with_columns(
        cell_type=pl.col("cell_type") + " activated memory subset"
    )
    ax = composition_plot(obs, "cell_type", "sample", condition="condition").ax
    _inside(ax)
    _nothing_touches(ax)
    assert ax.get_window_extent().height > 1.2 * _figure(ax).dpi


def test_abundance_has_ticks_over_a_narrow_range() -> None:
    obs = pl.DataFrame({"cell_type": ["T"] * 45 + ["B"] * 25})
    ax = abundance_plot(obs, "cell_type").ax
    _figure(ax).canvas.draw()
    low, high = ax.get_xlim()
    assert len([t for t in ax.get_xticks() if low <= t <= high]) >= 4
    _nothing_touches(ax)


def test_milo_medians_lie_over_the_dots(milo) -> None:
    ax = milo_violin_plot(milo).ax
    ticks = [line for line in ax.lines if len(set(line.get_xdata())) == 1]
    medians = [line for line in ticks if line.get_zorder() > 0]
    assert len(medians) == len(_names(ax))
    top = max(c.get_zorder() for c in ax.collections)
    assert min(line.get_zorder() for line in medians) > top


def test_milo_keys_the_dot_sizes(sc, milo) -> None:
    ax = milo_nhood_plot(sc, milo, embedding="pca").ax
    key = ax.get_legend()
    assert key.get_title().get_text() == "cells"
    cells = [int(t.get_text().replace(",", "")) for t in key.get_texts()]
    drawn = ax.collections[-1]
    size = {n: s for n, s in zip(cells, key.legend_handles, strict=True)}
    nodes = bv.pl.extract_milo_plot_data(sc, milo, embedding="pca", alpha=0.1).nodes
    largest = nodes["size"].to_numpy().max()
    assert max(cells) <= largest
    for n, handle in size.items():
        assert handle.get_markersize() ** 2 == pytest.approx(1 + 17 * n / largest)
    assert max(drawn.get_sizes()) <= 1 + 17
    _nothing_touches(ax)


def test_milo_keys_sit_close_to_the_cells(sc, milo) -> None:
    ax = milo_nhood_plot(sc, milo, embedding="pca").ax
    figure = _figure(ax)
    figure.canvas.draw()
    cells = ax.collections[0].get_offsets()
    right = ax.transData.transform(cells)[:, 0].max()
    (bar,) = [a for a in ax.child_axes]
    assert bar.get_title(loc="left") == r"log$_2$ FC"
    assert bar.get_window_extent().x0 - right < 0.4 * figure.dpi


def test_milo_violin_says_only_the_cutoff(milo) -> None:
    texts = [t.get_text() for t in milo_violin_plot(milo).ax.texts]
    assert "coloured: spatial FDR \u2264 0.1" in texts


def test_significant_means_the_same_in_both_milo_plots(sc, milo) -> None:
    """bixverse counts a neighbourhood at exactly `alpha` as significant."""
    info = milo.nhoods_info
    alpha = float(info["SpatialFDR"].sort()[info.height // 2])
    hits = info.filter(pl.col("SpatialFDR") <= alpha).height
    ax = milo_violin_plot(milo, alpha=alpha).ax
    ax.figure.canvas.draw()
    counted = [t for t in ax.texts if t.get_position()[0] in (56, 84)]
    assert sum(int(t.get_text()) for t in counted if t.get_text().isdigit()) == hits
    ax = milo_nhood_plot(sc, milo, embedding="pca", alpha=alpha).ax
    assert len(ax.collections[-1].get_offsets()) == hits


@pytest.mark.parametrize(
    "changes",
    [
        {"donor": pl.col("donor") + " of the replication cohort, biopsy"},
        {"condition": pl.format("interferon beta, {} hours", "condition")},
    ],
)
def test_composition_keeps_long_donor_and_condition_names_apart(changes) -> None:
    obs = _cohort(6).with_columns(**changes)
    for pair in (None, "donor"):
        ax = composition_plot(
            obs, "cell_type", "sample", condition="condition", id=pair
        ).ax
        _inside(ax)
        _nothing_touches(ax)


def test_composition_counts_stay_apart_at_column_width() -> None:
    plot = composition_plot(
        _cohort(16), "cell_type", "sample", condition="condition", id="donor"
    ).size(3.5, 2.5)
    _inside(plot.ax)
    _nothing_touches(plot.ax)


def test_composition_refuses_two_samples_in_one_place() -> None:
    obs = pl.DataFrame(
        {"sample": ["a", "b"], "donor": ["d"] * 2, "condition": ["x"] * 2}
    ).with_columns(cell_type=pl.lit("T"))
    with pytest.raises(ValueError, match="one sample"):
        composition_plot(
            obs, "cell_type", "sample", condition="condition", id="donor"
        ).ax


@pytest.mark.parametrize("plot", [abundance_plot, composition_plot])
def test_no_cells_says_so(plot) -> None:
    empty = _cohort(4).clear()
    args = ["cell_type"] + (["sample"] if plot is composition_plot else [])
    with pytest.raises(ValueError, match="No cells"):
        plot(empty, *args).ax


def test_abundance_never_marks_a_part_of_a_cell() -> None:
    obs = pl.DataFrame({"cell_type": ["T"] * 4 + ["B"]})
    ax = abundance_plot(obs, "cell_type").ax
    _figure(ax).canvas.draw()
    assert not [t for t in ax.get_xticklabels() if t.get_text().startswith("0")]
    assert ax.get_xlim()[0] < 1  # the single cell still has a stem


@pytest.mark.parametrize("name", ["abundance", "violin"])
def test_long_cell_type_names_stay_on_the_page(name, milo) -> None:
    cells = pl.format("A very long name of a cell type, number {}", pl.col("x") % 3)
    if name == "abundance":
        obs = pl.DataFrame({"x": range(300)}).select(cell_type=cells)
        plot = abundance_plot(obs, "cell_type")
    else:
        info = milo.nhoods_info.with_columns(x=pl.col("Nhood"))
        info = info.with_columns(majority_celltype=cells)
        plot = milo_violin_plot(dataclasses.replace(milo, nhoods_info=info))
    _inside(plot.ax)
    _nothing_touches(plot.ax)


def test_milo_note_fits_a_column(milo) -> None:
    plot = milo_violin_plot(milo).size(3.5, 2.5)
    _inside(plot.ax)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_milo_leaves_out_what_has_no_fold_change(sc, milo, bad) -> None:
    info = milo.nhoods_info
    broken = info.with_columns(
        logFC=pl.when(pl.int_range(pl.len()) % 3 == 0)
        .then(pl.lit(bad, dtype=pl.Float64))
        .otherwise(pl.col("logFC"))
    )
    there = broken.filter(pl.col("logFC").is_finite())
    odd = dataclasses.replace(milo, nhoods_info=broken)
    ax = milo_violin_plot(odd).ax
    ax.figure.canvas.draw()
    tested = [t.get_text() for t in ax.texts if t.get_position()[0] == 28]
    assert sum(int(n) for n in tested if n.isdigit()) == there.height

    # on the map they stay, in grey, and leave the colour scale alone
    ax = milo_nhood_plot(sc, odd, embedding="pca", alpha=0.5).ax
    hits = there.filter(pl.col("SpatialFDR") <= 0.5)
    assert [len(c.get_offsets()) for c in ax.collections][1:] == [
        info.height - hits.height,
        hits.height,
    ]
    top = hits["logFC"].abs().quantile(0.95)
    assert ax.collections[-1].get_clim() == pytest.approx((-top, top))
    text = f"{hits.height:,} of {info.height:,} neighbourhoods"
    assert any(text in t for t in _strings(ax))


def test_milo_with_no_fold_change_at_all_says_so(milo) -> None:
    info = milo.nhoods_info.with_columns(logFC=pl.lit(float("nan")))
    with pytest.raises(ValueError, match="finite"):
        milo_violin_plot(dataclasses.replace(milo, nhoods_info=info)).ax


@pytest.mark.parametrize(
    "grouping",
    [{}, {"condition": "condition"}, {"condition": "condition", "id": "donor"}],
)
def test_composition_has_no_empty_band_before_the_legend(grouping) -> None:
    ax = composition_plot(_cohort(16), "cell_type", "sample", **grouping).ax
    left = min(p.get_x() for p in ax.patches)
    right = max(p.get_x() + p.get_width() for p in ax.patches)
    low, high = ax.get_xlim()
    assert right < high <= right + 0.2
    assert left - 0.2 <= low < left


def test_milo_size_key_has_round_numbers(sc, milo) -> None:
    ax = milo_nhood_plot(sc, milo, embedding="pca").ax
    key = ax.get_legend()
    cells = [int(t.get_text().replace(",", "")) for t in key.get_texts()]
    assert cells == sorted(set(cells))
    assert all(str(n).rstrip("0") in ("1", "2", "5") for n in cells)


def test_down_and_up_are_headed_in_their_colours(milo) -> None:
    heads = {t.get_text(): t for t in milo_violin_plot(milo).ax.texts}
    assert to_hex(heads["Down"].get_color()) == DOWN
    assert to_hex(heads["Up"].get_color()) == UP


def test_composition_legend_sets_the_lineages_apart(obs: pl.DataFrame) -> None:
    cells = obs.with_columns(cell_type=pl.Series(["T", "B", "Mono", "DC"] * 25))
    ax = composition_plot(cells, "cell_type", "sample", lineages=LINEAGES).ax
    _figure(ax).canvas.draw()
    legend = ax.get_legend()
    assert legend is not None
    at = {t.get_text(): t.get_window_extent().y0 for t in legend.get_texts()}
    assert at["DC"] - at["Mono"] > 0  # top of the stack first
    assert at["Mono"] - at["B"] > 1.5 * (at["DC"] - at["Mono"])


@pytest.mark.parametrize("pair", [None, "donor"])
def test_composition_says_what_the_numbers_are(pair) -> None:
    ax = composition_plot(
        _cohort(6), "cell_type", "sample", condition="condition", id=pair
    ).ax
    head = _texts(ax)["Cells"]  # set as over every column of counts
    assert (head.get_fontsize(), head.get_fontweight()) == (5.5, "bold")
    _nothing_touches(ax)
    _inside(ax)


def test_composition_keeps_a_long_legend_on_the_page() -> None:
    """Many types, few samples: the legend is wider than the bars."""
    obs = _cohort(3, 24).with_columns(cell_type=pl.col("cell_type") + " memory subset")
    ax = composition_plot(obs, "cell_type", "sample").ax
    _inside(ax)
    _nothing_touches(ax)


def test_abundance_counts_millions_in_millions() -> None:
    obs = pl.DataFrame({"cell_type": ["T"] * 1_500_000 + ["B"] * 3})
    ax = abundance_plot(obs, "cell_type").ax
    _figure(ax).canvas.draw()
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert "1M" in ticks
    assert "1000k" not in ticks


@pytest.mark.parametrize("samples", [2, 4, 8])
def test_composition_never_breaks_a_condition_name(samples: int) -> None:
    obs = _cohort(samples).with_columns(
        condition=pl.col("condition").replace({"ctrl": "control", "stim": "stimulated"})
    )
    ax = composition_plot(obs, "cell_type", "sample", condition="condition").ax
    assert {"control", "stimulated"} <= set(_texts(ax))
    _nothing_touches(ax)
    _inside(ax)


@pytest.mark.parametrize("types", [3, 30])
def test_composition_lays_short_names_flat(types: int) -> None:
    obs = _cohort(16, types, "10{}")
    ax = composition_plot(obs, "cell_type", "sample").ax
    assert {t.get_rotation() for t in ax.get_xticklabels()} == {0}
    _nothing_touches(ax)
    _inside(ax)


def test_milo_violin_names_the_group_higher_on_each_side(milo) -> None:
    ax = milo_violin_plot(milo, groups=("ctrl", "stim")).ax
    ax.figure.canvas.draw()
    sides = [t for t in ax.texts if "higher in" in t.get_text()]
    left, right = sorted(sides, key=lambda t: t.get_window_extent().x0)
    assert "ctrl" in left.get_text() and "stim" in right.get_text()
    assert not any("higher in" in s for s in _strings(milo_violin_plot(milo).ax))


@pytest.mark.parametrize("groups", [("ctrl", "stim"), ("a" * 20, "b" * 20)])
def test_milo_nhood_names_the_ends_of_the_colour_bar(sc, milo, groups) -> None:
    plain = milo_nhood_plot(sc, milo, embedding="pca").ax
    ax = milo_nhood_plot(sc, milo, embedding="pca", groups=groups).ax
    figure = _figure(ax)
    figure.canvas.draw()
    (bar,) = ax.child_axes
    words = {t.get_text(): t for t in bar.texts}
    low, high = (words[f"higher in {g}"].get_window_extent() for g in groups)
    ends = bar.get_window_extent()
    assert low.y1 <= ends.y0 and high.y0 >= ends.y1
    key = ax.get_legend()
    assert key is not None and not low.overlaps(key.get_window_extent())
    assert high.x1 <= figure.bbox.x1 and low.x1 <= figure.bbox.x1
    assert not plain.child_axes[0].texts
    assert figure.get_figwidth() > _figure(plain).get_figwidth()
    _nothing_touches(ax)


def _dots(ax: Axes) -> list[list[float]]:
    """The counts drawn as dots, row by row from the top."""
    rows = [np.asarray(c.get_offsets()) for c in ax.collections]
    return [
        sorted(r[:, 0].tolist()) for r in sorted(rows, key=lambda r: r[:, 1].mean())
    ]


def test_abundance_shows_the_cells_of_every_sample() -> None:
    of = {"s1": (4, 10), "s2": (6, 20), "s3": (20, 90)}
    obs = pl.DataFrame(
        {
            "sample": [s for s, n in of.items() for _ in range(sum(n))],
            "cell_type": [t for n in of.values() for t in ["B"] * n[0] + ["T"] * n[1]],
        }
    )
    ax = abundance_plot(obs, "cell_type", sample="sample").ax
    assert _dots(ax) == [[4, 6, 20], [10, 20, 90]]
    ticks = [
        line.get_xdata()[0] for line in ax.lines if len(set(line.get_xdata())) == 1
    ]
    assert sorted(ticks) == [6, 20]  # the medians, and no stems
    assert {"30", "120"} <= set(_strings(ax))  # the totals stay
    assert ax.get_xlabel() == "Cells per sample (log scale)"
    assert ax.get_xlim()[0] == 2  # half the smallest count
    assert "0" not in [t.get_text() for t in ax.get_xticklabels()]
    _nothing_touches(ax)


def test_abundance_counts_a_sample_without_the_type_as_zero() -> None:
    obs = pl.DataFrame(
        {
            "sample": ["s1"] * 9 + ["s2"] * 8 + ["s3"] * 8,
            "cell_type": ["B"] * 4 + ["T"] * 5 + ["T"] * 16,
        }
    )
    ax = abundance_plot(obs, "cell_type", sample="sample").ax
    _figure(ax).canvas.draw()
    zero, b = sorted(set(_dots(ax)[0]))
    assert b == 4 and 0 < zero < 2 and len(_dots(ax)[0]) == 3
    at = dict(zip(ax.get_xticks(), ax.get_xticklabels(), strict=True))
    assert at[zero].get_text() == "0"
    (hair,) = [
        line for line in ax.lines
        if line.is_dashed() and len(set(line.get_xdata())) == 1
    ]  # fmt: skip
    assert zero < hair.get_xdata()[0] < 4
    # the median of 0, 0 and 4 is 0
    ticks = [
        line.get_xdata()[0] for line in ax.lines
        if not line.is_dashed() and len(set(line.get_xdata())) == 1
    ]  # fmt: skip
    assert zero in ticks
    _nothing_touches(ax)


def test_composition_takes_the_donor_as_sample_and_id(obs) -> None:
    with pytest.raises(ValueError, match="more than one"):
        composition_plot(
            obs.with_columns(donor=pl.lit("d1")),
            "cell_type",
            "donor",
            condition="condition",
            id="donor",
        ).ax
    # one sample per donor, so the donor is both
    frame = obs.with_columns(donor=pl.col("sample"))
    ax = composition_plot(
        frame, "cell_type", "donor", condition="condition", id="donor"
    ).ax
    assert [t.get_text() for t in ax.get_xticklabels()] == ["s1", "s2", "s3"]


def test_composition_line_under_the_condition_clears_large_counts() -> None:
    cells = _cohort(30, name="Patient_{}")
    obs = pl.concat([cells] * 1001)
    plot = composition_plot(obs, "cell_type", "sample", condition="condition")
    ax = plot.size(3.5, 2).ax
    figure = _figure(ax)
    figure.canvas.draw()
    counts = [t for t in ax.texts if t.get_text().replace(",", "").isdigit()]
    assert counts and all(len(t.get_text()) >= 6 for t in counts)
    line = min(ax.transData.transform((0, x.get_ydata()[0]))[1] for x in ax.lines)
    assert max(t.get_window_extent().y1 for t in counts) < line
