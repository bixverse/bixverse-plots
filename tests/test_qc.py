import time

import bixverse as bv
import numpy as np
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import FillBetweenPolyCollection, LineCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Rectangle

from bixverse_plots.look import _SAMPLES
from bixverse_plots.pl import (
    density_plot,
    joint_plot,
    mito_plot,
    raincloud_plot,
)

pytestmark = pytest.mark.usefixtures("nature")


def _strings(ax: Axes) -> list[str]:
    ax.figure.canvas.draw()
    return [t.get_text() for t in [*ax.texts, *ax.get_yticklabels()] if t.get_text()]


@pytest.fixture
def calls(sc):
    """QC of two samples, the second with ten cells far below the others."""
    values = np.random.default_rng(0).normal(3, 0.05, 200)
    values[190:] = 1.5
    return bv.qc.run_cell_qc(
        {"log10_nnz": values, "mt": np.abs(values - 3)},
        np.arange(200),
        groups=["s1"] * 100 + ["s2"] * 100,
        threshold=5.0,
    )


def test_qc_goes_by_sample_with_the_cutoffs_and_calls_of_bixverse(calls) -> None:
    axes = raincloud_plot(calls, metric_labels={"mt": "mitochondrial"}).ax
    assert len(axes) == 2
    top = axes[0]
    assert [t.get_text() for t in top.get_xticklabels()] == ["s1", "s2"]
    flagged = [int(calls.outlier_mat["log10_nnz"][i : i + 100].sum()) for i in (0, 100)]
    assert flagged[1] == 10
    shown = _strings(top)
    assert [s for s in shown if s in map(str, flagged)][:2] == list(map(str, flagged))
    cuts = calls.thresholds.filter(pl.col("metric") == "log10_nnz")
    drawn = {round(float(np.asarray(k.get_ydata())[0]), 6) for k in top.lines}
    for column in ("lower_threshold", "upper_threshold"):
        assert {round(v, 6) for v in cuts[column]} <= drawn
    assert axes[1].get_ylabel() == "mitochondrial"


def test_joint_plot_counts_every_cell() -> None:
    cells = pl.DataFrame({"lib_size": np.arange(1, 501), "nnz": np.arange(1, 501)})
    ax = joint_plot(cells).ax
    total = np.asarray(ax.collections[0].get_array()).sum()
    assert total == 500
    with pytest.raises(ValueError, match="nope"):
        joint_plot(cells, "nope").ax


def _flagged(ax: Axes) -> list[str]:
    """The red counts over the violins, left to right."""
    texts = [t for t in ax.texts if to_hex(t.get_color()) == "#b54c58"]
    return [t.get_text() for t in texts if t.get_text() != "Flagged"]


def _many(samples: int, cells: int = 40):
    rng = np.random.default_rng(0)
    return bv.qc.run_cell_qc(
        {"log10_nnz": rng.normal(3, 0.1, samples * cells)},
        np.arange(samples * cells),
        groups=[f"donor {i}" for i in range(samples)] * cells,
    )


def test_violin_counts_flagged_cells_that_cannot_be_drawn() -> None:
    values = np.random.default_rng(0).normal(3, 0.05, 100)
    values[:3] = -np.inf  # log10 of a cell with no genes
    qc = bv.qc.run_cell_qc({"log10_nnz": values}, np.arange(100))
    ax = raincloud_plot(qc).ax[0]
    assert _flagged(ax) == [str(int(qc.final("log10_nnz").sum()))]
    assert "100" in [t.get_text() for t in ax.texts]


def test_no_sample_takes_the_colour_of_the_flagged_cells() -> None:
    ax = raincloud_plot(_many(16)).ax[0]
    fills = {to_hex(c.get_facecolor()[0]) for c in ax.collections if c.get_alpha()}
    reds = {"#9b3339", "#c98f86", "#71353e", "#b9655f", "#b54c58"}
    assert len(fills) == 16
    assert not fills & reds


@pytest.mark.parametrize("samples", [1, 4, 16, 40])
def test_violin_fits_a_page_and_its_counts_do_not_collide(samples) -> None:
    plot = raincloud_plot(_many(samples))
    ax = plot.ax[0]
    assert plot.figure.get_figwidth() <= 7.2
    plot.figure.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])


def _cuts(ax: Axes) -> set[float]:
    """Every value at which a violin or a density plot draws a cutoff."""
    lines = {float(np.asarray(k.get_ydata())[0]) for k in ax.lines if k.is_dashed()}
    upright = {
        float(seg[0][0])
        for c in ax.collections
        if isinstance(c, LineCollection)
        and to_hex(tuple(np.asarray(c.get_edgecolor())[0])) == "#b54c58"
        for seg in c.get_segments()
    }
    return {round(v, 6) for v in lines | upright}


def test_a_table_is_called_on_the_scale_that_is_drawn() -> None:
    counts = np.random.default_rng(0).lognormal(7, 0.8, 400)
    counts[0] = 1e6  # so that both cutoffs are in view
    counts[1] = 1
    obs = pl.DataFrame({"s": ["a"] * 400, "nnz": counts, "log10_nnz": np.log10(counts)})
    raw, logged = (
        density_plot(obs, "s", "nnz").ax[0],
        density_plot(obs, "s", "log10_nnz").ax[0],
    )
    calls = bv.qc.per_cell_qc_outlier(np.log10(counts))
    assert str(int(calls.outlier.sum())) in _strings(raw)
    assert _strings(raw) == _strings(logged)
    low, high = calls.lower_threshold, calls.upper_threshold
    assert low is not None and high is not None
    assert _cuts(raw) == _cuts(logged) == {round(low, 6), round(high, 6)}
    named = density_plot(obs, "s", "nnz", metric_labels={"nnz": "Genes"}).ax[0]
    assert "Genes" in (named.get_xlabel(), named.get_ylabel())


@pytest.mark.parametrize("low", [0.0, -1.0])
def test_a_metric_that_has_no_log_says_what_to_do(low) -> None:
    # mostly zeros, as the share of mitochondrial counts can be
    obs = pl.DataFrame({"s": ["a"] * 10, "mt": [low] * 6 + [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="log_scale=False"):
        density_plot(obs, "s", "mt").ax
    assert density_plot(obs, "s", "mt", log_scale=False).ax is not None


def test_density_has_a_row_per_sample_with_cutoffs_and_calls(calls) -> None:
    ax = density_plot(calls, variable="log10_nnz").ax[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["s1", "s2"]
    assert ax.yaxis_inverted()  # s1 on top
    final = calls.final("log10_nnz")
    column = [t.get_text() for t in ax.texts if t.get_position()[0] == 56]
    assert column == ["Flagged", str(final[:100].sum()), str(final[100:].sum())]
    drawn = {
        round(float(seg[0][0]), 6)
        for c in ax.collections
        if hasattr(c, "get_segments")
        for seg in c.get_segments()
    }
    cuts = calls.thresholds.filter(metric="log10_nnz")
    for column_ in ("lower_threshold", "upper_threshold"):
        assert {round(v, 6) for v in cuts[column_]} <= drawn


def test_density_names_outlier_samples_and_takes_awkward_input() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(3, 0.05, 600)
    values[500:] -= 1  # the sixth sample is shallow as a whole
    qc = bv.qc.run_cell_qc(
        {"log10_nnz": values},
        np.arange(600),
        groups=[f"s{i}" for i in range(6) for _ in range(100)],
    )
    ax = density_plot(qc).ax[0]
    ax.figure.canvas.draw()
    bold = [t.get_text() for t in ax.get_yticklabels() if t.get_fontweight() == "bold"]
    assert qc.per_group_stats is not None
    stats = qc.per_group_stats.filter(metric="log10_nnz", is_outlier=True)
    assert "s5" in bold
    assert bold == sorted(stats["group"].to_list())
    assert density_plot(_many(40)).figure.get_figheight() < 9
    obs = pl.DataFrame({"s": ["a", "b", "b"], "n": [5.0, 7.0, 7.0]})
    assert density_plot(obs, "s", "n").ax is not None


def test_joint_plot_takes_cell_qc_and_labels() -> None:
    genes = np.arange(1.0, 101.0)
    qc = bv.qc.run_cell_qc(
        {"log10_lib_size": np.log10(2 * genes), "log10_nnz": np.log10(genes)},
        np.arange(100),
    )
    ax = joint_plot(qc, x_label="Fragments", y_label="TSS").ax
    assert np.asarray(ax.collections[0].get_array()).sum() == 100
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Fragments", "TSS")
    assert ax.get_xlim()[1] > 150  # counts, not their log10


def test_joint_plot_of_one_cell_and_of_an_empty_cell() -> None:
    one = pl.DataFrame({"lib_size": [10], "nnz": [5]})
    assert joint_plot(one).ax is not None
    with pytest.raises(ValueError, match="positive"):
        joint_plot(pl.DataFrame({"lib_size": [0, 3], "nnz": [0, 2]})).ax


def _collide(texts) -> bool:
    boxes = [t.get_window_extent() for t in texts if t.get_text()]
    return any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])


@pytest.mark.parametrize("plot", [raincloud_plot, density_plot])
def test_an_enum_sets_the_order_of_the_samples(plot) -> None:
    obs = pl.DataFrame(
        {"s": ["a", "b"] * 20, "nnz": np.arange(100, 140)},
        schema_overrides={"s": pl.Enum(["b", "a"])},
    )
    ax = plot(obs, "s", "nnz").ax[0]
    ticks = ax.get_xticklabels() if plot is raincloud_plot else ax.get_yticklabels()
    assert [t.get_text() for t in ticks] == ["b", "a"]


@pytest.mark.parametrize("plot", [raincloud_plot, density_plot])
def test_a_metric_with_nothing_to_draw_says_what_to_do(plot) -> None:
    obs = pl.DataFrame({"s": ["a"] * 10, "nnz": [0] * 10})
    with pytest.raises(ValueError, match="log_scale=False"):
        plot(obs, "s", "nnz").ax


def test_log_ticks_of_a_wide_metric_do_not_collide() -> None:
    values = np.random.default_rng(0).normal(3, 0.15, 400)
    values[:3] = 1.3, 1.5, 3.65
    plot = density_plot(bv.qc.run_cell_qc({"log10_nnz": values}, np.arange(400)))
    ax = plot.ax[0]
    plot.figure.canvas.draw()
    assert not _collide(ax.get_xticklabels())


def test_violin_counts_do_not_collide_at_a_smaller_size() -> None:
    plot = raincloud_plot(_many(16, 1500)).size(3.5, 2.5)
    ax = plot.ax[0]
    plot.figure.canvas.draw()
    assert not _collide(ax.texts)


@pytest.mark.parametrize("plot", [raincloud_plot, density_plot])
def test_long_sample_names_leave_room_for_the_data(plot) -> None:
    names = [f"patient_{i:02d}_bone_marrow_aspirate_rep_1x" for i in range(8)]
    values = np.random.default_rng(0).normal(3, 0.1, 400)
    qc = bv.qc.run_cell_qc({"log10_nnz": values}, np.arange(400), groups=names * 50)
    drawn = plot(qc)
    ax = drawn.ax[0]
    drawn.figure.canvas.draw()
    box = ax.get_window_extent()
    assert min(box.width, box.height) / drawn.figure.dpi > 1.2


def test_half_a_million_cells_draw_quickly() -> None:
    values = np.random.default_rng(0).normal(3, 0.1, 500_000)
    qc = bv.qc.run_cell_qc(
        {"log10_nnz": values}, np.arange(500_000), groups=["a", "b"] * 250_000
    )
    start = time.perf_counter()
    density_plot(qc).ax
    assert time.perf_counter() - start < 10


def _lab(colour, view) -> np.ndarray:
    """CIELAB of a colour as seen with a colour vision (Machado, severity 1)."""
    rgb = np.array(to_rgb(colour))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = (
        np.array(
            [
                [0.4124, 0.3576, 0.1805],
                [0.2126, 0.7152, 0.0722],
                [0.0193, 0.1192, 0.9505],
            ]
        )
        @ np.clip(np.array(view) @ linear, 0, 1)
        / [0.9505, 1, 1.089]
    )
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


_NORMAL = np.eye(3)
_PROTAN = [
    [0.1523, 1.0526, -0.2049],
    [0.1145, 0.7863, 0.0992],
    [-0.0039, -0.0481, 1.052],
]
_DEUTAN = [[0.3673, 0.8606, -0.228], [0.2801, 0.6725, 0.0474], [-0.0118, 0.043, 0.969]]


def test_density_is_one_grey_unless_colours_are_given() -> None:
    ax = density_plot(_many(16)).ax[0]
    ridges = [c for c in ax.collections if isinstance(c, FillBetweenPolyCollection)]
    assert {to_hex(c.get_facecolor()[0]) for c in ridges} == {"#aeb7bd"}
    assert not [p for p in ax.patches if isinstance(p, Rectangle)]
    assert len(ax.get_yticklabels()) == 16


def test_samples_stay_apart_from_flagged_and_their_neighbours_in_grey() -> None:
    colours = {f"donor {i}": c for i, c in enumerate(_SAMPLES)}
    ax = density_plot(_many(16), colours=colours).ax[0]
    strip = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_width() == 3]
    fills = [to_hex(p.get_facecolor()) for p in strip]
    assert len(set(fills)) == 16
    for view in (_NORMAL, _PROTAN, _DEUTAN):
        red = _lab("#b54c58", view)
        assert min(np.linalg.norm(_lab(c, view) - red) for c in fills) > 14.5
    light = [_lab(c, _NORMAL)[0] for c in fills]
    assert np.abs(np.diff(light)).min() > 11


@pytest.mark.parametrize("plot", [raincloud_plot, density_plot])
def test_a_log_axis_of_two_decades_has_ticks_between_them(plot) -> None:
    counts = np.random.default_rng(0).lognormal(6, 0.5, 400)
    counts[:2] = 12, 2500
    obs = pl.DataFrame({"s": ["a"] * 400, "nnz": counts})
    drawn = plot(obs, "s", "nnz")
    ax = drawn.ax[0]
    drawn.figure.canvas.draw()
    across = plot is density_plot
    ticks = ax.get_xticklabels() if across else ax.get_yticklabels()
    assert {"10", "30", "100", "300", "1,000"} <= {t.get_text() for t in ticks}
    assert not _collide(ticks)


def test_violin_and_density_set_their_counts_in_the_same_type() -> None:
    def style(plot, text):
        (t,) = [t for t in plot(_many(2, 100)).ax[0].texts if t.get_text() == text]
        return to_hex(t.get_color()), t.get_fontweight()

    for header in ("Cells", "Flagged"):
        assert style(raincloud_plot, header) == style(density_plot, header)


def test_joint_marginals_can_be_seen_on_paper() -> None:
    cells = pl.DataFrame({"lib_size": np.arange(1, 501), "nnz": np.arange(1, 501)})
    ax = joint_plot(cells).ax
    bars = [p for margin in ax.child_axes for p in margin.patches]
    assert bars
    rgb = np.array(to_rgb(bars[0].get_facecolor()))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    assert 1.05 / (linear @ [0.2126, 0.7152, 0.0722] + 0.05) > 1.9  # on white


def test_a_sample_of_a_few_cells_is_shown_cell_by_cell() -> None:
    obs = pl.DataFrame({"s": ["a"] * 5, "nnz": [100, 120, 130, 150, 400]})
    violin = raincloud_plot(obs, "s", "nnz").ax[0]
    assert not [c for c in violin.collections if c.get_alpha()]  # no violin body
    ax = density_plot(obs, "s", "nnz").ax[0]
    assert not [c for c in ax.collections if isinstance(c, FillBetweenPolyCollection)]
    upright = {
        round(10 ** float(seg[0][0]))
        for c in ax.collections
        if isinstance(c, LineCollection)
        for seg in c.get_segments()
    }
    assert set(obs["nnz"].to_list()) <= upright


def _marks(axis) -> list[str]:
    axis.figure.canvas.draw()
    return [t.get_text() for t in axis.get_ticklabels() if t.get_text()]


def test_one_range_has_the_same_ticks_in_every_qc_plot() -> None:
    genes = np.geomspace(150, 20_000, 400)
    obs = pl.DataFrame({"s": ["a"] * 400, "lib_size": genes, "nnz": genes})
    ticks = _marks(density_plot(obs, "s", "nnz", threshold=0.5).ax[0].xaxis)
    assert ticks == ["300", "1,000", "3,000", "10,000"]
    assert _marks(raincloud_plot(obs, "s", "nnz").ax[0].yaxis) == ticks
    joint = joint_plot(obs).ax
    assert _marks(joint.yaxis) == _marks(joint.xaxis) == ticks
    assert joint.child_axes[-1].get_title(loc="left") == "cells per\nhexagon"


def test_joint_plot_outlines_the_hexagons_that_are_mostly_flagged() -> None:
    rng = np.random.default_rng(0)
    genes = rng.normal(3, 0.05, 500)
    genes[:20] = 1.5
    counts = rng.normal(3.3, 0.05, 500)
    counts[30:35] = 4.5
    qc = bv.qc.run_cell_qc(
        {"log10_lib_size": counts, "log10_nnz": genes}, np.arange(500), threshold=5.0
    )
    # flagged or not, a cell that cannot be drawn is not counted
    genes = np.array(qc.metrics["log10_nnz"], dtype=float)
    genes[0] = np.nan
    qc.metrics["log10_nnz"] = genes
    flag = (qc.final("log10_lib_size") | qc.final("log10_nnz")) & np.isfinite(genes)
    ax = joint_plot(qc).ax
    density, marked = ax.collections[:2]
    assert len(marked.get_edgecolor()) == len(density.get_offsets())
    red = [to_hex(c) == "#b54c58" and c[3] > 0 for c in marked.get_edgecolor()]
    assert 0 < sum(red) <= flag.sum()
    assert not marked.get_facecolor().size or not marked.get_facecolor()[:, 3].any()
    low = np.asarray(marked.get_offsets())[:, 1] < 2  # log10 of the genes
    assert low.any() and np.array(red)[low].all()
    assert f"{flag.sum():,} of 499\ncells flagged" in _strings(ax)
    assert ax.get_legend().get_texts()[0].get_text() == "most cells\nflagged"
    assert "1,000" in [t.get_text() for t in ax.get_yticklabels()]


def test_joint_plot_marks_nothing_where_nothing_is_flagged() -> None:
    values = np.random.default_rng(0).normal(3, 0.05, 100)
    qc = bv.qc.run_cell_qc(
        {"log10_lib_size": values, "log10_nnz": values}, np.arange(100), threshold=50.0
    )
    ax = joint_plot(qc).ax
    assert len(ax.collections) == 1
    assert not ax.get_legend()


@pytest.fixture
def mito() -> pl.DataFrame:
    """Two samples of 300 cells, the first five of each dying."""
    rng = np.random.default_rng(0)
    share = rng.normal(0.05, 0.01, 600).clip(0.001)
    genes = rng.lognormal(7, 0.3, 600)
    share[[0, 1, 2, 3, 4, 300, 301, 302, 303, 304]] = 0.6
    return pl.DataFrame({"s": ["a"] * 300 + ["b"] * 300, "mito": share, "nnz": genes})


def test_mito_plot_marks_what_is_above_the_cutoff_of_each_sample(mito) -> None:
    axes = mito_plot(mito, "s").ax
    qc = bv.qc.run_cell_qc(
        {"mito": mito["mito"]}, np.arange(600), groups=mito["s"],
        directions={"mito": "above"},
    )  # fmt: skip
    assert qc.thresholds is not None
    for ax, sample in zip(axes, "ab", strict=True):
        ((cut,),) = qc.thresholds.filter(group=sample).select("upper_threshold").rows()
        above = int((mito.filter(s=sample)["mito"] > cut).sum())
        assert f"{above} of 300 cells above {100 * cut:.2g}%" in _strings(ax)
        (line,) = [k for k in ax.lines if k.is_dashed()]
        assert line.get_ydata()[0] ** 2 == pytest.approx(100 * cut)
        (cells,) = ax.collections
        height = np.asarray(cells.get_offsets())[:, 1] ** 2 / 100
        red = cells.get_facecolor()[:, 0] > cells.get_facecolor()[:, 2] + 0.1
        dying = height > 0.5
        assert dying.any() and red[dying].all()
        assert sum(sum(p.get_width() for p in c.patches) for c in ax.child_axes) >= 300


def test_mito_plot_takes_a_hard_cutoff_a_percentage_and_a_qc_result(mito) -> None:
    said = "5 of 300 cells above 20%"
    assert said in _strings(mito_plot(mito, "s", hard_threshold=0.2).ax[0])
    percent = mito.with_columns(pl.col("mito") * 100)
    assert said in _strings(mito_plot(percent, "s", hard_threshold=20).ax[0])
    with pytest.raises(ValueError, match="from 0 to 1"):
        mito_plot(mito, "s", hard_threshold=20).ax
    # the lower cutoff of a two-sided call is not the one that counts
    both = bv.qc.run_cell_qc(
        {"mito": mito["mito"], "log10_nnz": mito["nnz"].log10()},
        np.arange(600),
        groups=mito["s"],
        hard_thresholds={"mito": {"lower": 0.001, "upper": 0.2}},
        mad=False,
    )
    assert said in _strings(mito_plot(both).ax[0])
    with pytest.raises(ValueError, match="Not a metric"):
        mito_plot(both, variable="ribo").ax


def test_mito_plot_draws_a_sample_without_a_cutoff_or_genes(mito) -> None:
    qc = bv.qc.run_cell_qc(
        {"mito": mito["mito"], "log10_nnz": mito["nnz"].log10()},
        np.arange(600),
        hard_thresholds={"mito": {"lower": 0.001}},
        mad=False,
    )
    (ax,) = mito_plot(qc).ax
    assert not [k for k in ax.lines if k.is_dashed()]
    empty = mito.with_columns(nnz=pl.when(s="a").then(0.0).otherwise("nnz"))
    assert len(mito_plot(empty, "s").ax) == 1


def test_cells_without_a_number_are_left_out(mito) -> None:
    # 0 of 0 counts is NaN, on which bixverse panics
    broken = mito.with_columns(mito=pl.when(s="a").then(0.02).otherwise("mito"))
    broken = broken.with_columns(
        mito=pl.when(pl.int_range(pl.len()) == 0).then(np.nan).otherwise("mito")
    )
    said = [t for ax in mito_plot(broken, "s").ax for t in _strings(ax)]
    assert any("of 299 cells" in t for t in said)
    assert len(density_plot(broken, "s", "mito", log_scale=False).ax) == 1


def test_a_narrow_range_of_genes_keeps_its_ticks() -> None:
    cells = pl.DataFrame(
        {"s": ["a"] * 300, "nnz": np.linspace(400, 980, 300), "mito": 0.05}
    )
    ax = mito_plot(cells, "s").ax[0]
    assert len(ax.get_xticks()) >= 2
    left, right = ax.get_xlim()
    assert left < min(ax.get_xticks()) and max(ax.get_xticks()) < right


def test_mito_plot_can_be_read_when_all_shares_are_small(mito) -> None:
    (ax, *_) = mito_plot(mito.with_columns(pl.col("mito").clip(0, 0.04)), "s").ax
    assert len(ax.get_yticks()) >= 3


def test_mito_plot_wraps_long_sample_names(mito) -> None:
    names = {"a": "donor_101_interferon_beta_stimulated_rep1", "b": "x" * 40}
    axes = mito_plot(mito.with_columns(pl.col("s").replace(names)), "s").ax
    figure = axes[0].figure
    figure.canvas.draw()
    first, second = (ax._left_title.get_window_extent() for ax in axes[:2])
    assert not first.overlaps(second)
    for box in (first, second):
        assert figure.bbox.contains(*box.min) and figure.bbox.contains(*box.max)


def test_density_dashes_lie_over_the_next_ridge(calls) -> None:
    ax = density_plot(calls, variable="log10_nnz").ax[0]
    dashes = [k for k in ax.lines if k.get_marker() == "|"]
    ridges = [c for c in ax.collections if isinstance(c, FillBetweenPolyCollection)]
    assert len(dashes) == len(ridges) == 2
    assert dashes[0].get_zorder() > ridges[1].get_zorder()
