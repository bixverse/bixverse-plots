import inspect
import time
from itertools import combinations
from typing import cast

import bixverse as bv
import numpy as np
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_hex
from matplotlib.text import Annotation

from bixverse_plots.pl import (
    box_plot,
    raincloud_plot,
    violin_box_plot,
    violin_plot,
)

EVERY = [violin_plot, box_plot, violin_box_plot, raincloud_plot]

pytestmark = pytest.mark.usefixtures("nature")


def _bodies(ax: Axes) -> list[PolyCollection]:
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def _dots(ax: Axes) -> np.ndarray:
    dots = [c.get_offsets() for c in ax.collections if isinstance(c, PathCollection)]
    return np.ma.getdata(np.concatenate(dots))


def _texts(ax: Axes) -> list[str]:
    return [t.get_text() for t in ax.texts]


@pytest.fixture
def obs() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "sample": np.repeat(["s10", "s2"], [300, 100]),
            "condition": np.tile(["ctrl", "stim"], 200),
            "nnz": rng.integers(200, 3000, 400),
            "mito": np.linspace(0, 0.8, 400),
            "score": rng.normal(0, 1, 400),
        }
    )


def test_a_violin_is_a_shape_with_its_quartiles_and_no_cells(obs) -> None:
    ax = violin_plot(obs, "sample", "score").ax[0]
    assert len(_bodies(ax)) == 2
    of = [obs.filter(sample=s)["score"].to_numpy() for s in ("s2", "s10")]
    assert _dots(ax)[:, 1] == pytest.approx([np.median(v) for v in of])
    bars = [np.ptp(np.asarray(line.get_ydata())) for line in ax.lines]
    assert bars == pytest.approx([np.ptp(np.percentile(v, [25, 75])) for v in of])
    assert _texts(ax) == ["100", "300"]
    assert not ax.get_legend()


def test_two_conditions_share_a_violin_and_three_stand_side_by_side(obs) -> None:
    ax = violin_plot(obs, "sample", "score", split_by="condition").ax[0]
    ctrl, stim = _bodies(ax)[:2]
    spans = [np.asarray(b.get_paths()[0].vertices)[:, 0] for b in (ctrl, stim)]
    assert spans[0].max() < 0 < spans[1].min()  # left and right of the middle
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["ctrl", "stim"]
    three = obs.with_columns(condition=pl.Series(["a", "b", "c", "a"] * 100))
    violins = violin_plot(three, "sample", "score", split_by="condition").ax[0]
    assert len(_bodies(violins)) == 6
    assert (
        len(box_plot(three, "sample", "score", split_by="condition").ax[0].patches) == 6
    )


def test_a_gene_comes_from_the_object(sc) -> None:
    lineages = {"Lymphoid": ["T", "B"], "Myeloid": ["Mono", "DC"]}
    ax = violin_plot(sc, "cell_type", "g0", lineages=lineages).ax[0]
    cells = bv.pl.extract_gene_expression(sc, ["g0"], obs_cols=["cell_type"])
    known = [cells.filter(cell_type=t)["g0"].median() for t in ("T", "B", "Mono")]
    assert _dots(ax)[:, 1] == pytest.approx(known)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["T", "B", "Mono"]
    assert ax.yaxis.label.get_fontstyle() == "italic"
    with pytest.raises(ValueError, match="nothere"):
        violin_plot(sc.obs(), "cell_type", "nothere").ax
    with pytest.raises(ValueError, match="nowhere"):
        violin_plot(sc, "nowhere", "g0").ax


@pytest.mark.parametrize("plot", EVERY)
def test_quality_control_brings_its_cutoffs(obs, plot) -> None:
    qc = bv.qc.run_cell_qc(
        {"score": obs["score"].to_numpy(), "log10_nnz": np.log10(obs["nnz"])},
        np.arange(400),
        groups=obs["sample"].to_list(),
    )
    axes = plot(qc).ax
    assert len(axes) == 2
    dashed = [line for line in axes[0].lines if line.get_linestyle() == "--"]
    assert qc.thresholds is not None
    limits = qc.thresholds.filter(metric="score")
    known = [*limits["lower_threshold"], *limits["upper_threshold"]]
    drawn = [float(np.asarray(line.get_ydata())[0]) for line in dashed]
    assert sorted(drawn) == pytest.approx(sorted(known))
    assert "1,000" in [t.get_text() for t in axes[1].get_yticklabels()]
    with pytest.raises(ValueError, match="CellQc"):
        plot(qc, "sample").ax


def test_a_box_shows_every_value_of_a_few_and_the_outliers_of_many(obs) -> None:
    few = obs.group_by("sample", maintain_order=True).head(8)
    assert sorted(_dots(box_plot(few, "sample", "score").ax[0])[:, 1]) == (
        pytest.approx(sorted(few["score"]))
    )
    values = obs["score"].to_numpy().copy()
    values[5] = 40
    ax = box_plot(obs.with_columns(score=values), "sample", "score").ax[0]
    drawn = _dots(ax)[:, 1]
    assert drawn.max() == 40
    assert len(drawn) < 20


def test_a_few_cells_have_no_shape_to_estimate(obs) -> None:
    few = obs.group_by("sample", maintain_order=True).head(9)
    ax = violin_plot(few, "sample", "score").ax[0]
    assert not _bodies(ax)
    assert len(_dots(ax)) == 18


def test_only_the_counts_of_bixverse_are_logged_unasked(obs) -> None:
    def top(variable: str, **kwargs) -> float:
        return violin_plot(obs, "sample", variable, **kwargs).ax[0].get_ylim()[1]

    assert top("nnz") < 4 < 100 < top("nnz", log_scale=False)
    assert top("score") > 2
    with pytest.raises(ValueError, match="log_scale=False"):
        violin_plot(obs.with_columns(nnz=0), "sample", "nnz").ax
    assert top("mito") > 0.5  # a share is no count, and zero is a share


@pytest.mark.parametrize("plot", EVERY)
def test_colours_and_awkward_groups(obs, plot) -> None:
    colours = {"s2": "#112233", "s10": "#445566"}
    ax = plot(obs, "sample", "score", colours=colours).ax[0]
    if plot in (violin_plot, raincloud_plot):
        shades = [
            to_hex(np.asarray(b.get_facecolor())[0].tolist()) for b in _bodies(ax)
        ]
        assert shades == list(colours.values())
    with pytest.raises(ValueError, match="s10"):
        plot(obs, "sample", "score", colours={"s2": "red"}).ax
    flat = obs.with_columns(score=1.0)  # one value has no spread
    plot(flat, "sample", "score", split_by="condition").ax
    # a level that a group lacks leaves its half empty
    plot(obs.filter(sample="s2") .vstack(obs.filter(sample="s10", condition="ctrl")),
         "sample", "score", split_by="condition").ax  # fmt: skip


@pytest.mark.parametrize("plot", EVERY)
def test_half_a_million_cells_draw_quickly(plot, tmp_path) -> None:
    rng = np.random.default_rng(0)
    big = pl.DataFrame(
        {"s": rng.integers(0, 12, 500_000).astype(str), "v": rng.normal(size=500_000)}
    )
    start = time.perf_counter()
    plot(big, "s", "v").save(tmp_path / "a.png", dpi=100)
    assert time.perf_counter() - start < 6


def test_the_same_call_draws_the_same_data_as_any_of_the_four(obs) -> None:
    def frame(plot) -> tuple:
        ax = plot(obs, "sample", "nnz", split_by="condition").ax[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        return labels, ax.get_ylabel(), ax.get_ylim(), _texts(ax)

    assert len({repr(frame(plot)) for plot in EVERY}) == 1
    shared = [
        [p for p in inspect.signature(plot).parameters if p != "detected"]
        for plot in EVERY
    ]
    assert shared.count(shared[0]) == len(EVERY)


def test_a_raincloud_shows_and_counts_every_flagged_cell(obs) -> None:
    values = obs["score"].to_numpy().copy()
    values[:4] = 40
    qc = bv.qc.run_cell_qc(
        {"score": values}, np.arange(400), groups=obs["sample"].to_list()
    )
    ax = raincloud_plot(qc).ax[0]
    red = [t.get_text() for t in ax.texts if to_hex(t.get_color()) == "#b54c58"]
    flagged = qc.final("score")
    assert red == [str(flagged[300:].sum()), str(flagged[:300].sum())]
    assert (_dots(ax)[:, 1] == 40).sum() == 4
    assert {"Cells", "Flagged"} <= set(_texts(ax))


@pytest.mark.parametrize("plot", [violin_box_plot, raincloud_plot])
def test_the_box_in_a_shape_is_that_of_the_values(obs, plot) -> None:
    ax = plot(obs, "sample", "score").ax[0]
    values = obs.filter(sample="s2")["score"].to_numpy()
    box = np.asarray(ax.patches[0].get_path().vertices)[:, 1]
    assert (box.min(), box.max()) == pytest.approx(
        tuple(np.percentile(values, [25, 75]))
    )
    assert len(_bodies(ax)) == 2


def test_a_raincloud_never_draws_one_cell_twice_or_all_of_many(obs) -> None:
    ax = raincloud_plot(obs, "sample", "score").ax[0]
    assert len(_dots(ax)) == 400  # up to 300 cells of each sample
    big = pl.concat([obs] * 2).with_columns(
        score=pl.Series(np.random.default_rng(1).normal(size=800))
    )
    drawn = _dots(raincloud_plot(big, "sample", "score").ax[0])[:, 1]
    assert len(drawn) == len(np.unique(drawn)) == 500


def test_on_a_log_axis_the_drawn_cells_are_counted_and_the_zeros_named() -> None:
    values = np.r_[np.full(96, 5), np.zeros(904), np.full(1_000, 5)]
    frame = pl.DataFrame({"s": np.repeat(["a", "b"], 1_000), "v": values})
    ax = violin_plot(frame, "s", "v", log_scale=True).ax[0]
    assert _texts(ax) == ["96", "1,000", "904 cells at 0 not shown"]
    assert _texts(violin_plot(frame, "s", "v").ax[0]) == ["1,000", "1,000"]
    qc = bv.qc.run_cell_qc({"nnz": values}, np.arange(2_000), groups=frame["s"])
    of_qc = [s for s in _texts(violin_plot(qc).ax[0]) if s == "1,000"]
    assert of_qc == ["1,000", "1,000"]  # every cell, with no note on zeros


def test_each_half_of_a_split_group_has_its_own_count_lying_flat(obs) -> None:
    ax = box_plot(obs, "sample", "score", split_by="condition").ax[0]
    assert _texts(ax) == ["50", "50", "150", "150"]
    at = [t.xy[0] for t in cast("list[Annotation]", ax.texts)]
    assert at == pytest.approx([-0.215, 0.215, 0.785, 1.215])
    many = pl.concat([obs] * 15).with_columns(  # 100 cells in each of 60 halves
        sample=pl.Series([f"s{i % 20}" for i in range(6_000)]),
        condition=pl.Series(["a", "b", "c"] * 2_000),
    )
    texts = cast(
        "list[Annotation]",
        box_plot(many, "sample", "nnz", split_by="condition").ax[0].texts,
    )
    assert {t.get_rotation() for t in texts} == {0}
    # two rows, no staircase, and they go on alternating into the next group
    assert [t.xyann[1] for t in texts[:6]] == [3, 10, 3, 10, 3, 10]
    shares = violin_plot(many, "sample", "score", split_by="condition", detected=True)
    said = cast("list[Annotation]", shares.ax[0].texts)
    heights = [t.xyann[1] for t in said if "%" in t.get_text()]
    assert heights[:6] == [3, 10, 3, 10, 3, 10]


def test_one_column_may_be_both_groups_and_split(obs) -> None:
    ax = violin_plot(obs, "condition", "score", split_by="condition").ax[0]
    assert _texts(ax) == ["200", "0", "0", "200"]


def test_every_cutoff_is_in_view_unless_no_value_could_reach_it() -> None:
    values = np.linspace(10, 20, 100)

    def bottom(cutoff: float) -> float:
        qc = bv.qc.run_cell_qc(
            {"score": values},
            np.arange(100),
            hard_thresholds={"score": {"lower": cutoff}},
            mad=False,
        )
        return violin_plot(qc).ax[0].get_ylim()[0]

    assert bottom(9.8) == pytest.approx(9.392)
    assert bottom(2) == pytest.approx(1.28)
    assert bottom(-3) == pytest.approx(9.6)  # the values are never below zero


@pytest.mark.parametrize("plot", EVERY)
def test_every_shape_counts_the_cells_quality_control_flags(obs, plot) -> None:
    values = obs["score"].to_numpy().copy()
    values[:4] = 40
    qc = bv.qc.run_cell_qc(
        {"score": values, "other": obs["score"].to_numpy()},
        np.arange(400),
        groups=obs["sample"].to_list(),
    )
    first, second = plot(qc).ax
    for ax, metric in ((first, "score"), (second, "other")):
        red = [t.get_text() for t in ax.texts if to_hex(t.get_color()) == "#b54c58"]
        flagged = qc.final(metric)
        assert red == [str(flagged[300:].sum()), str(flagged[:300].sum())]
    assert {"Cells", "Flagged"} <= set(_texts(first))
    assert "Flagged" in _texts(second)
    assert "Cells" not in _texts(second)
    count = str((obs["sample"] == obs["sample"][0]).sum())
    assert count in _texts(first) and count not in _texts(second)


def _zeros() -> pl.DataFrame:
    """Of 200 cells a half: ctrl a 30, stim a 199, ctrl b 0, stim b 200 above 0."""
    of = [np.r_[np.ones(n), np.zeros(200 - n)] for n in (30, 199, 0, 200)]
    return pl.DataFrame(
        {
            "type": np.repeat(["a", "b"], 400),
            "condition": np.tile(np.repeat(["ctrl", "stim"], 200), 2),
            "gene": np.concatenate(of),
        }
    )


@pytest.mark.parametrize("plot", [violin_plot, violin_box_plot])
def test_detected_writes_the_share_above_zero_under_each_half(plot) -> None:
    ax = plot(_zeros(), "type", "gene", split_by="condition", detected=True).ax[0]
    under = [t for t in ax.texts if "%" in t.get_text()]
    assert [t.get_text() for t in under] == ["15%", ">99%", "0%", "100%"]
    at = [t.xy[0] for t in cast("list[Annotation]", under)]
    assert at == pytest.approx([-0.215, 0.215, 0.785, 1.215])
    assert "Cells > 0" in _texts(ax)
    bottom, top = ax.get_ylim()
    assert bottom < -0.115
    assert all(0 <= t <= top for t in ax.get_yticks())
    whole = plot(_zeros(), "type", "gene", detected=True).ax[0]
    assert [t for t in _texts(whole) if "%" in t] == ["57%", "50%"]


def test_detected_shares_that_would_touch_take_a_step() -> None:
    many = pl.DataFrame(
        {
            "s": [f"s{i % 20}" for i in range(2_000)],
            "c": [("a", "b")[i // 20 % 2] for i in range(2_000)],
            "v": np.ones(2_000),
        }
    )
    ax = violin_plot(many, "s", "v", split_by="c", detected=True).ax[0]
    under = [t for t in cast("list[Annotation]", ax.texts) if t.get_text() == "100%"]
    assert [t.xyann[1] for t in under[:2]] == [3, 10]


def test_detected_needs_an_axis_that_holds_zero(obs) -> None:
    with pytest.raises(ValueError, match="detected"):
        violin_plot(obs, "sample", "nnz", detected=True).ax
    qc = bv.qc.run_cell_qc(
        {"score": obs["score"].to_numpy()}, np.arange(400), groups=obs["sample"]
    )
    with pytest.raises(ValueError, match="detected"):
        violin_plot(qc, detected=True).ax


def _donors() -> pl.DataFrame:
    """Two groups, two parts, four donors; d3 has no stim in group b."""
    rows = [
        (g, c, f"d{d}", 10.0 * i + 4 * j + d)
        for i, g in enumerate("ab")
        for j, c in enumerate(("ctrl", "stim"))
        for d in range(4)
        if (g, c, d) != ("b", "stim", 3)
    ]
    return pl.DataFrame(rows, schema=["type", "condition", "donor", "v"], orient="row")


def _lines(ax: Axes) -> list[tuple]:
    lines = [ln for ln in ax.lines if ln.get_linewidth() == 0.4]
    ends = [
        (
            tuple(np.round(np.asarray(ln.get_xdata(), float), 6).tolist()),
            tuple(np.asarray(ln.get_ydata(), float).tolist()),
        )
        for ln in lines
    ]
    return sorted(ends, key=lambda end: end[1])


def test_pair_joins_the_dots_of_one_donor() -> None:
    def draw(frame: pl.DataFrame) -> Axes:
        return box_plot(
            frame, "type", "v", split_by="condition", paired=True, sample_key="donor"
        ).ax[0]

    ax = draw(_donors())
    lines = _lines(ax)
    assert [y for _, y in lines] == [(d, 4 + d) for d in range(4)] + [
        (10 + d, 14 + d) for d in range(3)
    ]
    dots = {tuple(np.round(p, 6)) for p in _dots(ax)}
    assert len(dots) == 15  # d3 keeps its dot
    for x, y in lines:
        assert {(x[0], y[0]), (x[1], y[1])} <= dots
        assert x[1] - x[0] == pytest.approx(0.43)  # the same sideways offset
    shuffled = draw(_donors().sample(fraction=1, shuffle=True, seed=1))
    assert _lines(shuffled) == lines
    plain = box_plot(_donors(), "type", "v", split_by="condition").ax[0]
    assert not _lines(plain)


def test_pair_needs_one_value_per_donor() -> None:
    with pytest.raises(ValueError, match="one value per donor"):
        box_plot(_donors(), "type", "v", paired=True, sample_key="donor").ax
    twice = pl.concat([_donors(), _donors()])
    with pytest.raises(ValueError, match="one value per donor"):
        box_plot(
            twice, "type", "v", split_by="condition", paired=True, sample_key="donor"
        ).ax
    crowd = pl.DataFrame(
        {
            "type": "a",
            "condition": ["ctrl", "stim"] * 51,
            "donor": [str(i // 2) for i in range(102)],
            "v": 1.0,
        }
    )
    with pytest.raises(ValueError, match="at most 50"):
        box_plot(
            crowd, "type", "v", split_by="condition", paired=True, sample_key="donor"
        ).ax
    with pytest.raises(ValueError, match="nope"):
        box_plot(
            _donors(), "type", "v", split_by="condition", paired=True, sample_key="nope"
        ).ax


@pytest.mark.parametrize("plot", EVERY)
def test_no_cells_is_nothing_to_draw(plot, obs) -> None:
    with pytest.raises(ValueError, match="No cells"):
        plot(obs.head(0), "sample", "score").ax


def test_values_without_a_log_are_not_called_zeros(obs) -> None:
    odd = obs.with_columns(
        score=pl.Series([np.nan] * 5 + [-1.0] * 3 + [10.0] * 392, nan_to_null=False)
    )
    ax = violin_plot(odd, "sample", "score", log_scale=True).ax[0]
    said = [t.get_text() for t in [*ax.texts, *ax.figure.texts]]
    said += [ax.get_title(loc="left"), ax.get_title()]
    assert any("8 cells without a log not shown" in t for t in said), said
    assert not any("at 0" in t for t in said)


def test_counts_and_shares_of_many_narrow_split_groups_stand_upright() -> None:
    def draw(groups: int) -> Axes:
        rng = np.random.default_rng(0)
        n = groups * 2_200
        frame = pl.DataFrame(
            {
                "g": [f"g{i:02}" for i in range(groups) for _ in range(2_200)],
                "c": ["a", "b"] * (n // 2),
                "v": rng.poisson(1.0, n),
            }
        )
        plot = violin_plot(frame, "g", "v", split_by="c", detected=True)
        return plot.size("column").ax[0] if groups > 5 else plot.ax[0]

    ax = draw(18)
    ax.figure.canvas.draw()
    for wanted in (lambda t: "%" in t, lambda t: t.replace(",", "").isdigit()):
        texts = [t for t in ax.texts if wanted(t.get_text())]
        assert len(texts) == 36
        assert {t.get_rotation() for t in texts} == {90}
        # the ink, not the line box, which has room for tails no digit has
        boxes = [t.get_window_extent().expanded(0.8, 1) for t in texts]
        assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
    assert {t.get_rotation() for t in draw(5).texts} == {0}


def test_a_legend_of_many_parts_flattens_and_narrows_no_plot(obs) -> None:
    def frame(parts: int) -> Axes:
        names = [f"a rather long name of part {i}" for i in range(parts)]
        table = obs.with_columns(part=pl.Series(names * (400 // parts)))
        ax = box_plot(table, "condition", "score", split_by="part").ax[0]
        ax.figure.canvas.draw()
        return ax

    few, some, many = frame(2), frame(8), frame(16)
    legend = many.get_legend()
    assert legend is not None
    box, key = many.get_window_extent(), legend.get_window_extent()
    assert box.height > 0.8 * key.height
    assert key.y0 >= 0 and key.y1 <= many.figure.bbox.y1
    # 8 boxes a group at 0.2 inches each, not less the legend (16 meet the page)
    assert some.get_window_extent().width > 2 * 8 * 0.19 * some.figure.dpi
    assert many.figure.bbox.height > few.figure.bbox.height
