"""The tests written on the distribution plots, each against a direct SciPy call."""

from itertools import combinations
from typing import Any, cast

import bixverse as bv
import numpy as np
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Annotation
from scipy import stats

from bixverse_plots.pl import (
    box_plot,
    raincloud_plot,
    violin_box_plot,
    violin_plot,
)
from bixverse_plots.significance import _adjusted, _folded, _p_text, _p_value

EVERY = [violin_plot, box_plot, violin_box_plot, raincloud_plot]

pytestmark = pytest.mark.usefixtures("nature")


@pytest.fixture
def cells() -> pl.DataFrame:
    """Three types, two conditions, six donors, twenty cells of each."""
    rng = np.random.default_rng(3)
    rows = [
        (t, c, f"d{d}", 0.8 * i * j + 0.5 * j + 0.3 * d + e)
        for i, t in enumerate(("T", "B", "Mono"))
        for j, c in enumerate(("ctrl", "stim"))
        for d in range(6)
        for e in rng.normal(size=20)
    ]
    return pl.DataFrame(rows, schema=["type", "condition", "donor", "v"], orient="row")


def _of(frame: pl.DataFrame, **where: str) -> np.ndarray:
    return frame.filter(**where)["v"].to_numpy()


def _means(frame: pl.DataFrame, **where: str) -> np.ndarray:
    some = frame.filter(**where)
    return some.group_by("donor").agg(pl.col("v").mean()).sort("donor")["v"].to_numpy()


def _labels(ax: Axes) -> list[str]:
    """The p-values, stars and n/a, from left to right, then bottom to top."""
    found = [t for t in ax.texts if t.get_gid() == "test"]
    found.sort(key=lambda t: (round(t.get_position()[1], 3), t.get_position()[0]))
    return [t.get_text() for t in found]


def _brackets(ax: Axes) -> list[list[float]]:
    """Where the tips of every bracket stand, in groups."""
    lines = [ln for ln in ax.lines if ln.get_gid() == "test"]
    tips = [sorted({round(float(x), 1) for x in np.ravel(ln.get_xdata())})
            for ln in lines]  # fmt: skip
    return sorted(tips)


def _footnote(ax: Axes) -> str:
    return " ".join(ax.texts[-1].get_text().split())


def test_a_p_value_is_written_with_two_digits_and_never_as_zero() -> None:
    known = {
        0.0078125: "p = 0.0078",
        0.0504: "p = 0.050",
        1.0: "p = 1.0",
        2.13e-5: "p = 2.1\N{MULTIPLICATION SIGN}10$^{-5}$",
        0.00099: "p = 9.9\N{MULTIPLICATION SIGN}10$^{-4}$",
        0.0: "p < 10$^{-300}$",
    }
    assert {p: _p_text(p, False) for p in known} == known
    cut = {0.051: "ns", 0.05: "*", 0.01: "**", 0.001: "***", 0.0001: "****"}
    assert {p: _p_text(p, True) for p in cut} == cut
    assert _p_text(np.nan, True) == _p_text(np.nan, False) == "n/a"


def test_the_adjustments_leave_out_what_was_not_tested() -> None:
    p = np.array([0.01, np.nan, 0.04, 0.03])
    # by hand: 3 x 0.01, 2 x 0.03, then not below the one before
    assert _adjusted(p, "holm") == pytest.approx(
        [0.03, np.nan, 0.06, 0.06], nan_ok=True
    )
    known = stats.false_discovery_control([0.01, 0.04, 0.03])
    assert _adjusted(p, "BH")[[0, 2, 3]] == pytest.approx(known)
    known = stats.false_discovery_control([0.01, 0.04, 0.03], method="by")
    assert _adjusted(p, "BY")[[0, 2, 3]] == pytest.approx(known)
    assert _adjusted(p, "bonferroni") == pytest.approx(
        [0.03, np.nan, 0.12, 0.09], nan_ok=True
    )
    assert _adjusted(np.array([0.6, 0.7]), "holm") == pytest.approx([1, 1])
    assert _adjusted(p, "none") == pytest.approx(p, nan_ok=True)


@pytest.mark.parametrize("plot", EVERY)
def test_the_parts_are_compared_in_every_group(cells, plot) -> None:
    ax = plot(cells, "type", "v", split_by="condition", method="wilcoxon").ax[0]
    p = [
        stats.mannwhitneyu(
            _of(cells, type=t, condition="ctrl"), _of(cells, type=t, condition="stim")
        ).pvalue
        for t in ("B", "Mono", "T")
    ]
    assert _labels(ax) == [_p_text(v, False) for v in _adjusted(np.array(p), "holm")]
    assert _brackets(ax) == [[-0.2, 0.2], [0.8, 1.2], [1.8, 2.2]]
    assert _footnote(ax) == (
        "Wilcoxon rank-sum, every value counted as independent, Holm adjusted"
    )


@pytest.mark.parametrize("plot", EVERY)
def test_a_plot_without_a_test_has_none(cells, plot) -> None:
    ax = plot(cells, "type", "v", split_by="condition").ax[0]
    assert _labels(ax) == [] == _brackets(ax)
    for extra in ({"ref_group": "T"}, {"sample_key": "donor"}, {"label": "p.signif"}):
        with pytest.raises(ValueError, match="`method`"):
            plot(cells, "type", "v", **extra).ax


@pytest.mark.parametrize("plot", EVERY)
@pytest.mark.parametrize(
    ("test", "direct", "name"),
    [
        ("wilcoxon", stats.wilcoxon, "Wilcoxon signed-rank"),
        ("t-test", stats.ttest_rel, "t-test"),
    ],
)
def test_paired_donors_average_their_cells(cells, plot, test, direct, name) -> None:
    # a box draws the donors themselves, the others the cells
    frame = cells
    if plot is box_plot:
        frame = cells.group_by("type", "condition", "donor").agg(pl.col("v").mean())
    ax = plot(
        frame,
        "type",
        "v",
        split_by="condition",
        method=test,
        paired=True,
        sample_key="donor",
        p_adjust_method="none",
    ).ax[0]
    p = [
        direct(*(_means(cells, type=t, condition=c) for c in ("ctrl", "stim"))).pvalue
        for t in ("B", "Mono", "T")
    ]
    assert _labels(ax) == [_p_text(v, False) for v in p]
    assert _footnote(ax) == f"{name}, paired by donor (n = 6), not adjusted for 3 tests"


def test_an_id_compares_donor_means_and_still_draws_the_cells(cells) -> None:
    def draw(**extra) -> Axes:
        return violin_plot(cells, "condition", "v", **extra).ax[0]

    ax = draw(method="t-test", sample_key="donor")
    of = [_means(cells, condition=c) for c in ("ctrl", "stim")]
    p = stats.ttest_ind(*of, equal_var=False).pvalue
    assert _labels(ax) == [_p_text(p, False)]
    assert _footnote(ax) == "Welch's t-test, one mean per donor (n = 6 per group)"
    assert ax.get_ylim() == draw().get_ylim()
    assert [t.get_text() for t in ax.texts][:2] == ["360", "360"]


def test_one_global_test_over_all_groups(cells) -> None:
    of = [_of(cells, type=t) for t in ("B", "Mono", "T")]
    for test, direct, name in (
        ("kruskal", stats.kruskal, "Kruskal-Wallis"),
        ("anova", stats.f_oneway, "One-way ANOVA"),
    ):
        ax = violin_plot(cells, "type", "v", method=test).ax[0]
        assert _labels(ax) == [f"{name}, {_p_text(direct(*of).pvalue, False)}"]
        assert _brackets(ax) == [[0, 1, 2]]  # a tip on every group in it
    ax = violin_plot(
        cells, "type", "v", method="friedman", paired=True, sample_key="donor"
    ).ax[0]
    p = stats.friedmanchisquare(*(_means(cells, type=t) for t in ("B", "Mono", "T")))
    assert _labels(ax) == [f"Friedman, {_p_text(p.pvalue, False)}"]
    assert "Friedman, paired by donor (n = 6)" in _footnote(ax)


def test_a_global_test_per_group_when_it_has_three_parts(cells) -> None:
    three = cells.with_columns(
        condition=pl.Series(["a", "b", "c"] * (cells.height // 3))
    )
    ax = box_plot(
        three, "type", "v", split_by="condition", method="kruskal", p_adjust_method="BH"
    ).ax[0]
    p = [
        stats.kruskal(*(_of(three, type=t, condition=c) for c in "abc")).pvalue
        for t in ("B", "Mono", "T")
    ]
    known = stats.false_discovery_control(p)
    assert _labels(ax) == [_p_text(v, False) for v in known]
    assert _footnote(ax).endswith("BH adjusted")
    assert _brackets(ax) == [[-0.3, 0, 0.3], [0.7, 1, 1.3], [1.7, 2, 2.3]]


def test_every_pair_of_a_few_groups_and_too_many_are_refused(cells) -> None:
    ax = violin_plot(cells, "type", "v", method="wilcoxon", p_adjust_method="none").ax[
        0
    ]
    of = [_of(cells, type=t) for t in ("B", "Mono", "T")]
    p = {
        (i, j): _p_text(stats.mannwhitneyu(of[i], of[j]).pvalue, False)
        for i, j in combinations(range(3), 2)
    }
    # neighbours in one row, the wide one above them
    assert _labels(ax) == [p[0, 1], p[1, 2], p[0, 2]]
    many = cells.with_columns(type=pl.Series([f"g{i % 6}" for i in range(720)]))
    with pytest.raises(ValueError, match=r"15 pairs.*`comparisons=`"):
        violin_plot(many, "type", "v", method="t-test").ax
    violin_plot(many, "type", "v", method="t-test", comparisons=[("g0", "g5")]).ax


def test_named_pairs_and_a_global_line(cells) -> None:
    ax = box_plot(
        cells,
        "type",
        "v",
        method="kruskal",
        comparisons=[("T", "B"), ["Mono", "T"]],
        sample_key="donor",
    ).ax[0]
    of = {t: _means(cells, type=t) for t in ("B", "Mono", "T")}
    p = [stats.mannwhitneyu(of[a], of["T"]).pvalue for a in ("Mono", "B")]
    near, far = (_p_text(v, False) for v in _adjusted(np.array(p), "holm"))
    whole = _p_text(stats.kruskal(*of.values()).pvalue, False)
    assert _labels(ax) == [near, far, f"Kruskal-Wallis, {whole}"]
    assert _brackets(ax) == [[0, 1, 2], [0, 2], [1, 2]]
    assert "Kruskal-Wallis over all, Wilcoxon rank-sum per pair" in _footnote(ax)


def test_one_group_is_the_reference(cells) -> None:
    ax = violin_plot(cells, "type", "v", method="t-test", ref_group="Mono").ax[0]
    of = {t: _of(cells, type=t) for t in ("B", "Mono", "T")}
    p = [stats.ttest_ind(of["Mono"], of[t], equal_var=False).pvalue for t in ("B", "T")]
    first, last = (_p_text(v, False) for v in _adjusted(np.array(p), "holm"))
    assert _labels(ax) == [first, "ref.", last]
    assert _brackets(ax) == []
    assert "each against Mono" in _footnote(ax)


def test_pairs_of_groups_compare_like_with_like(cells) -> None:
    ax = violin_plot(
        cells,
        "type",
        "v",
        split_by="condition",
        method="wilcoxon",
        comparisons=[("B", "T")],
        p_adjust_method="none",
    ).ax[0]
    p = [
        stats.mannwhitneyu(
            _of(cells, type="B", condition=c), _of(cells, type="T", condition=c)
        ).pvalue
        for c in ("ctrl", "stim")
    ]
    assert _labels(ax) == [_p_text(v, False) for v in p]
    assert _brackets(ax) == [[-0.2, 1.8], [0.2, 2.2]]
    assert _footnote(ax).startswith("Wilcoxon rank-sum within each condition, every")


def test_names_that_are_not_there_or_mixed_are_refused(cells) -> None:
    def draw(**extra: Any) -> Axes:
        return violin_plot(
            cells, "type", "v", split_by="condition", method="wilcoxon", **extra
        ).ax[0]

    with pytest.raises(ValueError, match="`p_adjust_method`: choose a `method`"):
        violin_plot(cells, "type", "v", p_adjust_method="BH").ax
    for pairs in ([("T", "nope")], [("T", "stim")], [("T", "T")], []):
        with pytest.raises(ValueError, match="`comparisons`"):
            draw(comparisons=pairs)
    with pytest.raises(ValueError, match="`ref_group` is one of"):
        draw(ref_group="nope")
    with pytest.raises(ValueError, match="not both"):
        draw(ref_group="T", comparisons=[("T", "B")])
    twice = draw(comparisons=[("ctrl", "stim"), ("stim", "ctrl")])
    assert _labels(twice) == _labels(draw())


def test_incomplete_pairs_are_left_out_and_counted(cells) -> None:
    lost = cells.filter(
        ~((pl.col("type") == "B") & (pl.col("condition") == "stim")
          & pl.col("donor").is_in(["d0", "d5"]))
    )  # fmt: skip
    ax = violin_plot(
        lost,
        "type",
        "v",
        split_by="condition",
        method="t-test",
        paired=True,
        sample_key="donor",
    ).ax[0]
    some = lost.filter(type="B", donor="d0")
    assert some.height == 20
    p = []
    for t in ("B", "Mono", "T"):
        both = cells if t != "B" else cells.filter(~pl.col("donor").is_in(["d0", "d5"]))
        of = [_means(both, type=t, condition=c) for c in ("ctrl", "stim")]
        p.append(stats.ttest_rel(*of).pvalue)
    assert _labels(ax) == [_p_text(v, False) for v in _adjusted(np.array(p), "holm")]
    assert "(n = 4 to 6, 2 incomplete pairs left out)" in _footnote(ax)


def test_what_cannot_be_tested_says_so(cells) -> None:
    few = cells.filter((pl.col("type") != "B") | (pl.col("donor") == "d0"))
    ax = violin_plot(
        few,
        "type",
        "v",
        split_by="condition",
        method="wilcoxon",
        paired=True,
        sample_key="donor",
    ).ax[0]
    assert _labels(ax)[0] == "n/a"
    assert "n/a: fewer than 2 values, or all the same" in _footnote(ax)
    flat = cells.with_columns(v=pl.lit(1.0))
    steps = cells.with_columns(v=(pl.col("condition") == "stim").cast(pl.Float64))
    alone = cells.with_columns(donor=pl.col("donor") + pl.col("condition"))
    hopeless: list[tuple[pl.DataFrame, Any, dict[str, Any]]] = [
        (flat, "wilcoxon", {}),
        (flat, "kruskal", {}),
        (flat, "wilcoxon", {"paired": True, "sample_key": "donor"}),
        (steps, "t-test", {}),  # no spread within a group: p would be 0
        (steps, "anova", {}),
        (steps, "t-test", {"paired": True, "sample_key": "donor"}),
        (
            alone,
            "wilcoxon",
            {"paired": True, "sample_key": "donor"},
        ),  # no donor in both
    ]
    for frame, test, extra in hopeless:
        with pytest.raises(ValueError, match="cannot be run"):
            violin_plot(frame, "condition", "v", method=test, **extra).ax


def test_asking_for_what_does_not_exist(cells) -> None:
    qc = bv.qc.run_cell_qc({"v": cells["v"].to_numpy()}, np.arange(cells.height))
    for plot in EVERY:
        with pytest.raises(ValueError, match="CellQc"):
            plot(qc, method="wilcoxon").ax
    with pytest.raises(ValueError, match="paired ANOVA"):
        violin_plot(
            cells, "type", "v", method="anova", paired=True, sample_key="donor"
        ).ax
    with pytest.raises(ValueError, match="three"):
        violin_plot(
            cells, "condition", "v", method="friedman", paired=True, sample_key="donor"
        ).ax
    with pytest.raises(ValueError, match="method='friedman'"):
        violin_plot(
            cells, "type", "v", method="kruskal", paired=True, sample_key="donor"
        ).ax
    with pytest.raises(ValueError, match="method='kruskal'"):
        violin_plot(cells, "type", "v", method="friedman", sample_key="donor").ax
    with pytest.raises(ValueError, match="`paired` needs `sample_key`"):
        violin_plot(cells, "type", "v", method="t-test", paired=True).ax
    with pytest.raises(ValueError, match="nope"):
        violin_plot(cells, "type", "v", method="t-test", sample_key="nope").ax


def test_boxes_without_a_split_join_their_donors(cells) -> None:
    donors = cells.group_by("condition", "donor").agg(pl.col("v").mean())
    ax = box_plot(
        donors, "condition", "v", paired=True, sample_key="donor", method="wilcoxon"
    ).ax[0]
    of = [_means(donors, condition=c) for c in ("ctrl", "stim")]
    assert _labels(ax) == [_p_text(stats.wilcoxon(*of).pvalue, False)]
    joined = [ln for ln in ax.lines if ln.get_linewidth() == 0.4]
    ends = sorted(tuple(np.asarray(ln.get_ydata()).tolist()) for ln in joined)
    assert ends == sorted(zip(*(v.tolist() for v in of), strict=True))


def test_a_log_scale_tests_what_is_drawn(cells) -> None:
    counts = cells.with_columns(v=(10 ** (pl.col("v") / 4)).ceil())
    ax = violin_plot(
        counts.vstack(counts.head(1).with_columns(v=pl.lit(0.0))),
        "condition", "v", log_scale=True, method="t-test",
    ).ax[0]  # fmt: skip
    of = [np.log10(_of(counts, condition=c)) for c in ("ctrl", "stim")]
    p = stats.ttest_ind(*of, equal_var=False).pvalue
    assert _labels(ax) == [_p_text(p, False)]
    assert _footnote(ax).startswith("1 cells at 0 not shown Welch's")
    assert _footnote(ax).endswith("; without the 1 not drawn")


def test_a_gene_of_the_object_counts_its_cells(sc) -> None:
    ax = violin_plot(sc, "condition", "g0", method="wilcoxon", label="p.signif").ax[0]
    assert "every cell counted as independent" in _footnote(ax)
    assert "* p ≤ 0.05" in _footnote(ax)


def test_a_handful_against_thousands_is_quick() -> None:
    rng = np.random.default_rng(0)
    frame = pl.DataFrame({"s": ["a"] * 5 + ["b"] * 9_000, "v": rng.normal(size=9_005)})
    ax = violin_plot(frame, "s", "v", method="wilcoxon").ax[0]
    known = stats.mannwhitneyu(
        frame["v"][:5].to_numpy(), frame["v"][5:].to_numpy(), method="asymptotic"
    )
    assert _labels(ax) == [_p_text(known.pvalue, False)]


def test_a_test_leaves_room_for_the_counts_of_the_halves() -> None:
    many = pl.DataFrame(
        {
            "g": [f"g{i % 5}" for i in range(60_000)],
            "c": [("a", "b")[i % 2] for i in range(60_000)],
            "v": np.random.default_rng(0).normal(size=60_000),
        }
    )
    ax = violin_plot(many, "g", "v", split_by="c", method="t-test").ax[0]
    assert {t.xyann[1] for t in cast("list[Annotation]", ax.texts[:10])} == {3}


def _overlaps(ax: Axes) -> list[tuple[str, str]]:
    """Every two texts of the plot that touch each other."""
    figure = ax.get_figure(root=True)
    assert isinstance(figure, Figure)
    figure.canvas.draw()
    texts = [t for t in [*ax.texts, *ax.get_xticklabels()] if t.get_text()]
    if legend := ax.get_legend():
        texts += [*legend.get_texts(), legend.get_title()]
    boxes = [(t.get_text(), t.get_window_extent()) for t in texts]
    page = figure.bbox.extents  # every text is on the page
    for text, box in boxes:
        assert box.x0 >= page[0] - 1 and box.x1 <= page[2] + 1, text
        assert box.y0 >= page[1] - 1 and box.y1 <= page[3] + 1, text
    lines = [
        ("bracket", ln.get_window_extent()) for ln in ax.lines if ln.get_gid() == "test"
    ]
    return [
        (a, b)
        for (a, one), (b, two) in combinations(boxes + lines, 2)
        if not (a == b == "bracket")
        and min(one.x1, two.x1) - max(one.x0, two.x0) > 0.5
        and min(one.y1, two.y1) - max(one.y0, two.y0) > 0.5
    ]


@pytest.mark.parametrize("plot", EVERY)
@pytest.mark.parametrize("width", [None, "column"])
@pytest.mark.parametrize("groups", [2, 5, 8])
@pytest.mark.parametrize("split", [False, True])
def test_no_text_touches_another(plot, width, groups, split) -> None:
    rng = np.random.default_rng(1)
    n = 12_000
    names = [f"Group {i}" for i in range(groups)]
    of = rng.integers(0, groups, n)
    part = rng.integers(0, 2, n)
    frame = pl.DataFrame(
        {
            "g": [names[i] for i in of],
            "condition": [("ctrl", "stim")[i] for i in part],
            "v": rng.normal(size=n) + 0.05 * of * (1 + part),
        }
    )
    extra: dict[str, Any] = {"split_by": "condition"}
    if not split:
        extra = {"ref_group": names[0]}
    pairs = [(names[0], n) for n in names[1:]]
    every = [extra, {"method": "kruskal", "comparisons": pairs}]
    for call in every if groups < 8 or width is None else every[:1]:
        drawn = plot(frame, "g", "v", **{"method": "t-test"} | call)
        ax = (drawn.size(width) if width else drawn).ax[0]
        assert _overlaps(ax) == []


def test_brackets_follow_the_frame_that_a_panel_gives(cells) -> None:
    one = violin_plot(cells, "type", "v", split_by="condition", method="t-test")
    two = box_plot(cells, "type", "v", method="kruskal", comparisons=[("T", "B")])
    drawn = (one | two).size("page").ax
    assert all(_overlaps(np.ravel(part)[0]) == [] for part in drawn)


def test_the_p_values_are_those_of_r() -> None:
    # ToothGrowth of R: `wilcox.test`, `t.test`, `kruskal.test` and `aov` print these
    vc = [4.2, 11.5, 7.3, 5.8, 6.4, 10, 11.2, 11.2, 5.2, 7, 16.5, 16.5, 15.2, 17.3,
          22.5, 17.3, 13.6, 14.5, 18.8, 15.5, 23.6, 18.5, 33.9, 25.5, 26.4, 32.5,
          26.7, 21.5, 23.3, 29.5]  # fmt: skip
    oj = [15.2, 21.5, 17.6, 9.7, 14.5, 10, 8.2, 9.4, 16.5, 9.7, 19.7, 23.3, 23.6,
          26.4, 20, 25.2, 25.8, 21.2, 14.5, 27.3, 25.5, 26.4, 22.4, 24.5, 24.8, 30.9,
          26.4, 27.3, 29.4, 23]  # fmt: skip
    a, b = np.array(vc), np.array(oj)
    doses = [np.r_[a[i : i + 10], b[i : i + 10]] for i in (0, 10, 20)]
    known = [
        ("wilcoxon", False, [a, b], 0.06449),
        ("wilcoxon", True, [a, b], 0.004313),
        ("t-test", False, [a, b], 0.06063),
        ("t-test", True, [a, b], 0.00255),
        ("wilcoxon", False, doses[:2], 7.021e-06),
        ("kruskal", False, doses, 1.475e-09),
        ("anova", False, doses, 9.533e-16),
    ]
    for test, paired, samples, p in known:
        assert _p_value(test, paired, samples) == pytest.approx(p, rel=1e-3)
    # and the help page of `wilcox.test`, where nothing is tied
    first = np.array([1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30])
    second = np.array([0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29])
    assert _p_value("wilcoxon", True, [first, second]) == pytest.approx(0.0390625)


def test_a_group_of_one_does_not_stop_a_test_over_all(cells) -> None:
    one = cells.filter((pl.col("type") != "B") | (pl.col("donor") == "d0"))
    ax = violin_plot(one, "type", "v", method="kruskal", sample_key="donor").ax[0]
    of = [_means(one, type=t) for t in ("B", "Mono", "T")]
    assert [len(v) for v in of] == [1, 6, 6]
    p = _p_text(stats.kruskal(*of).pvalue, False)
    assert _labels(ax) == [f"Kruskal-Wallis, {p}"]
    assert "(n = 1 to 6 per group)" in _footnote(ax)


def test_sets_and_pairs_left_out_are_told_apart(cells) -> None:
    lost = cells.filter(~((pl.col("type") == "B") & pl.col("donor").is_in(["d0"])))
    ax = violin_plot(
        lost, "type", "v", method="friedman", paired=True, sample_key="donor",
        comparisons=[("T", "B"), ("T", "Mono")],
    ).ax[0]  # fmt: skip
    assert "1 incomplete set and 1 incomplete pair left out" in _footnote(ax)


def test_equal_changes_are_tied_whatever_the_unit() -> None:
    a, b = np.array([5, 1, 6, 4, 7, 2, 4.0]), np.array([10, 10, 8, 10, 8, 9, 2.0])
    tenths = _p_value("wilcoxon", True, [a / 10, b / 10])
    assert tenths == pytest.approx(_p_value("wilcoxon", True, [a, b]))


def test_a_folded_note_keeps_the_method_of_adjustment_whole() -> None:
    note = "Friedman over all, paired by donor (n = 8 per group), Holm adjusted"
    for room in (1.5, 2.0, 2.5, 3.0, 3.5):
        assert "Holm\N{NO-BREAK SPACE}adjusted" in _folded(note, room)
