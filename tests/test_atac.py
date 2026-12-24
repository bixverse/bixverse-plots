"""The ATAC plots, on frames shaped like those of `bixverse.atac`."""

import time
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import FillBetweenPolyCollection, PathCollection
from matplotlib.colors import to_hex
from matplotlib.text import Text

import bixverse_plots as bp
from bixverse_plots.atac import _compact, peak_to_gene_plot
from bixverse_plots.look import DOWN, HAIR, UP, _fills


def _lengths(groups, n=600):
    length = np.arange(1, n + 1)
    rows = []
    for i, g in enumerate(groups):
        count = (1000 * np.exp(-length / (80 + i)) + 1).astype(np.int64)
        rows.append(
            pl.DataFrame(
                {
                    "group": [g] * n,
                    "length": length,
                    "fragments": count,
                    "fraction": count / count.sum(),
                }
            )
        )
    return pl.concat(rows)


def _tss(groups, half=2000):
    offset = np.arange(-half, half + 1)
    rows = []
    for i, g in enumerate(groups):
        enrichment = 1 + (20 - i * 0.5) * np.exp(-((offset / 200) ** 2))
        rows.append(
            pl.DataFrame(
                {
                    "group": [g] * len(offset),
                    "offset": offset,
                    "insertions": (100 * enrichment).astype(np.int64),
                    "enrichment": enrichment,
                }
            )
        )
    return pl.concat(rows)


def _depth(cor, dropped=()):
    return pl.DataFrame(
        {
            "component": np.arange(1, len(cor) + 1),
            "depth_cor": cor,
            "dropped": [i + 1 in dropped for i in range(len(cor))],
        }
    )


def _texts(ax):
    return [t.get_text() for t in ax.texts]


def _legend(ax):
    legend = ax.get_legend()
    return [t.get_text() for t in legend.get_texts()] if legend else []


def _data_lines(ax):
    return [line for line in ax.lines if len(line.get_xdata()) > 2]


def _collisions(figure):
    with plt.style.context("bixverse_plots.nature"):  # as `Plot.save` draws
        figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = [
        (t.get_text(), t.get_window_extent(renderer).shrunk(0.95, 0.9))
        for t in figure.findobj(Text)
        if t.get_visible() and t.get_text().strip()
    ]
    return [
        (a, b)
        for i, (a, one) in enumerate(boxes)
        for b, two in boxes[i + 1 :]
        if one.overlaps(two) and (a, one.bounds) != (b, two.bounds)
    ]


def test_lengths_draw_one_line_per_group_in_order_as_percent():
    frame = _lengths(["b", "a"])
    ax = bp.pl.fragment_length_plot(frame).ax
    lines = _data_lines(ax)
    expected = frame.filter(group="b")["fraction"].to_numpy() * 100
    np.testing.assert_allclose(lines[0].get_ydata(), expected)
    assert [t.split()[0] for t in _legend(ax)] == ["b", "a"]
    assert ax.get_xlim() == (0, 600)


def test_lengths_mark_the_nucleosome_classes():
    ax = bp.pl.fragment_length_plot(_lengths(["all"])).ax
    at = {line.get_xdata()[0] for line in ax.lines if len(line.get_xdata()) == 2}
    assert {147, 294, 441} <= at
    assert {"free", "mono", "di"} <= {t.split()[0] for t in _texts(ax)}
    assert ax.get_legend() is None
    assert any("fragments" in t for t in _texts(ax))


def test_lengths_take_colours_and_a_log_axis():
    ax = bp.pl.fragment_length_plot(
        _lengths(["a", "b"]), log_scale=True, colours={"a": "#000000", "b": "#ff0000"}
    ).ax
    assert [to_hex(li.get_color()) for li in _data_lines(ax)] == ["#000000", "#ff0000"]
    assert ax.get_yscale() == "log"
    with pytest.raises(ValueError, match="colours"):
        _ = bp.pl.fragment_length_plot(_lengths(["a"]), colours={}).ax


@pytest.mark.parametrize(
    ("plot", "make"),
    [(bp.pl.fragment_length_plot, _lengths), (bp.pl.tss_profile_plot, _tss)],
)
def test_many_groups_get_a_panel_each(plot, make):
    groups = [f"sample {i}" for i in range(22)]
    drawn = plot(make(groups))
    axes = drawn.ax
    assert len(axes) == 22
    assert axes[3].get_title().startswith("sample 3")
    assert _collisions(drawn.figure) == []


@pytest.mark.parametrize(
    ("plot", "make"),
    [(bp.pl.fragment_length_plot, _lengths), (bp.pl.tss_profile_plot, _tss)],
)
def test_long_names_do_not_collide(plot, make):
    groups = [f"a very long sample name, replicate {i}" for i in range(4)]
    drawn = plot(make(groups))
    assert _collisions(drawn.figure) == []


def test_tss_draws_the_column_asked_for_and_labels_the_score():
    frame = _tss(["all"])
    ax = bp.pl.tss_profile_plot(frame).ax
    np.testing.assert_allclose(_data_lines(ax)[0].get_ydata(), frame["enrichment"])
    assert "peak 21.0" in _texts(ax)
    raw = bp.pl.tss_profile_plot(frame, value="insertions").ax
    np.testing.assert_allclose(_data_lines(raw)[0].get_ydata(), frame["insertions"])
    assert not any("peak" in t for t in _texts(raw))


def test_tss_legend_gives_each_peak():
    ax = bp.pl.tss_profile_plot(_tss(["a", "b"])).ax
    assert _legend(ax) == ["a  21.0", "b  20.5"]
    # "TSS score" is bixverse's per-cell `atac_tss_enrichment`, another number
    assert ax.get_legend().get_title().get_text() == "peak enrichment"


def test_tss_group_without_background_is_not_scored():
    bad = _tss(["b"]).with_columns(enrichment=pl.lit(float("nan")))
    ax = bp.pl.tss_profile_plot(pl.concat([_tss(["a"]), bad])).ax
    assert _legend(ax) == ["a  21.0", "b  n.d."]


def test_lsi_draws_values_and_marks_what_tracks_depth():
    drawn = bp.pl.lsi_depth_plot(_depth([0.9, -0.1, -0.8, 0.2], dropped=(1,)))
    ax = drawn.ax
    xy = np.vstack(
        [c.get_offsets() for c in ax.collections if isinstance(c, PathCollection)]
    )
    assert sorted(map(tuple, xy.tolist())) == [
        (1, 0.9), (2, -0.1), (3, -0.8), (4, 0.2),
    ]  # fmt: skip
    red = {
        float(x)
        for c in ax.collections
        if isinstance(c, PathCollection)
        for (x, _), edge in zip(c.get_offsets(), c.get_edgecolor(), strict=False)
        if to_hex(edge) == UP
    }
    assert red == {1.0, 3.0}
    assert {0.75, -0.75} <= {line.get_ydata()[0] for line in ax.lines}
    assert any("r = 0.90" in t for t in _texts(ax))
    assert _legend(ax) == ["in the embedding", "left out"]
    assert _collisions(drawn.figure) == []


@pytest.mark.parametrize("n", [1, 5, 50])
def test_lsi_axis_has_no_component_zero(n):
    ticks = bp.pl.lsi_depth_plot(_depth([0.1] * n)).ax.get_xticks()
    assert 1 <= min(ticks) <= max(ticks) <= n


def test_lsi_without_dropped_has_no_legend_and_takes_a_threshold():
    ax = bp.pl.lsi_depth_plot(_depth([0.3, -0.1]), threshold=0.5).ax
    assert ax.get_legend() is None
    assert {0.5, -0.5} <= {line.get_ydata()[0] for line in ax.lines}


@pytest.mark.parametrize(
    "plot",
    [bp.pl.fragment_length_plot, bp.pl.tss_profile_plot, bp.pl.lsi_depth_plot],
)
def test_missing_columns_are_named(plot):
    with pytest.raises(ValueError, match="not in frame"):
        _ = plot(pl.DataFrame({"x": [1]})).ax


def test_they_sit_in_a_panel():
    drawn = bp.panel(
        bp.pl.fragment_length_plot(_lengths(["a", "b"])),
        bp.pl.tss_profile_plot(_tss(["a", "b"])),
        bp.pl.lsi_depth_plot(_depth([0.9, 0.1], dropped=(1,))),
    )
    assert _collisions(drawn.figure) == []


def test_region_names_stay_apart_in_a_narrow_plot():
    drawn = bp.pl.fragment_length_plot(_lengths(["all"], n=1000)).size(2.3, 2.4)
    assert _collisions(drawn.figure) == []


@pytest.mark.parametrize(
    ("plot", "make"),
    [(bp.pl.fragment_length_plot, _lengths), (bp.pl.tss_profile_plot, _tss)],
)
def test_an_enum_keeps_its_own_order(plot, make):
    kind = pl.Enum(["z", "a"])
    frame = make(["a", "z"]).with_columns(pl.col("group").cast(kind))
    ax = plot(frame).ax
    assert [t.split()[0] for t in _legend(ax)] == ["z", "a"]


@pytest.mark.parametrize(
    ("plot", "make"),
    [(bp.pl.fragment_length_plot, _lengths), (bp.pl.tss_profile_plot, _tss)],
)
def test_rows_without_a_group_are_left_out(plot, make):
    frame = make(["a"])
    lost = frame.with_columns(group=pl.lit(None, pl.String))
    ax = plot(pl.concat([frame, lost])).ax
    assert len(_data_lines(ax)) == 1


@pytest.mark.parametrize(
    ("plot", "make"),
    [(bp.pl.fragment_length_plot, _lengths), (bp.pl.tss_profile_plot, _tss)],
)
def test_an_empty_frame_says_what_to_do(plot, make):
    with pytest.raises(ValueError, match="fragment_profiles"):
        _ = plot(make(["a"]).head(0)).ax


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("at", [2, 40])
def test_lsi_label_of_a_full_correlation_stays_inside(sign, at):
    cor = [0.05] * 40
    cor[at - 1] = 0.99 * sign
    drawn = bp.pl.lsi_depth_plot(_depth(cor, dropped=(1,)))
    ax = drawn.ax
    assert _collisions(drawn.figure) == []
    with plt.style.context("bixverse_plots.nature"):
        drawn.figure.canvas.draw()
    renderer = cast("FigureCanvasAgg", drawn.figure.canvas).get_renderer()
    (label,) = [t for t in ax.texts if "component" in t.get_text()]
    text, box = label.get_window_extent(renderer), ax.get_window_extent(renderer)
    assert box.y0 <= text.y0 and text.y1 <= box.y1


def test_samples_have_the_colours_of_every_other_plot():
    groups = [f"s{i}" for i in range(6)]
    for plot, make in (
        (bp.pl.tss_profile_plot, _tss),
        (bp.pl.fragment_length_plot, _lengths),
    ):
        lines = _data_lines(plot(make(groups)).ax)
        assert [to_hex(li.get_color()) for li in lines] == _fills(groups, None)


def test_sixty_samples_save_quickly_and_keep_every_point_of_their_own(tmp_path):
    noise = np.random.default_rng(0).uniform(0.9, 1.1, 60 * 4001)
    frame = _tss([f"s{i}" for i in range(60)])  # real profiles are jagged
    frame = frame.with_columns(enrichment=pl.col("enrichment") * noise)
    start = time.perf_counter()
    drawn = bp.pl.tss_profile_plot(frame)
    drawn.save(tmp_path / "tss.pdf")
    assert time.perf_counter() - start < 14
    axes = drawn.ax
    own = frame.filter(group="s7")["enrichment"].to_numpy()
    np.testing.assert_allclose(axes[7].lines[60].get_ydata(), own)
    # the others behind it reach the same heights
    behind = max(float(line.get_ydata().max()) for line in axes[7].lines[:60])
    assert behind == frame["enrichment"].max()


def _fill_heights(ax):
    """Every height at which a filled area of the axes has a corner."""
    return [
        np.concatenate([p.vertices[:, 1] for p in c.get_paths()])
        for c in ax.collections
        if isinstance(c, FillBetweenPolyCollection)
    ]


@pytest.mark.parametrize(
    ("plot", "make", "column", "scale", "floor"),
    [
        (bp.pl.fragment_length_plot, _lengths, "fraction", 100, 0),
        (bp.pl.tss_profile_plot, _tss, "enrichment", 1, 1),
    ],
)
def test_one_group_is_filled_and_several_are_not(plot, make, column, scale, floor):
    frame = make(["a"])
    (heights,) = _fill_heights(plot(frame).ax)
    assert heights.max() == pytest.approx(frame[column].to_numpy().max() * scale)
    assert heights.min() == pytest.approx(floor, abs=0.2)
    assert _fill_heights(plot(make(["a", "b"])).ax) == []
    many = plot(make([f"s{i}" for i in range(9)])).ax
    assert [len(_fill_heights(ax)) for ax in many] == [1] * 9


def test_tss_names_the_background_line_of_one_group():
    assert "background" in _texts(bp.pl.tss_profile_plot(_tss(["a"])).ax)
    raw = bp.pl.tss_profile_plot(_tss(["a"]), value="insertions").ax
    assert "background" not in _texts(raw)


@pytest.mark.parametrize("n", [1, 9])
def test_an_area_on_a_log_axis_has_no_floor_so_it_is_not_filled(n):
    frame = _lengths([f"s{i}" for i in range(n)])
    drawn = bp.pl.fragment_length_plot(frame, log_scale=True)
    ax = drawn.ax if n == 1 else drawn.ax[0]
    assert _fill_heights(ax) == []
    assert len(ax.yaxis.get_minorticklocs()) == 0


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("first, second", [(0.90, 0.80), (0.95, 0.92)])
def test_lsi_label_stands_clear_of_the_stems_beside_it(first, second, sign):
    cor = [first * sign, second * sign] + [0.05] * 18
    drawn = bp.pl.lsi_depth_plot(_depth(cor))
    ax = drawn.ax
    with plt.style.context("bixverse_plots.nature"):
        drawn.figure.canvas.draw()
    renderer = cast("FigureCanvasAgg", drawn.figure.canvas).get_renderer()
    (label,) = [t for t in ax.texts if "component 1" in t.get_text()]
    box = label.get_window_extent(renderer)
    for x, r in enumerate(cor, 1):
        (at, floor), (_, head) = ax.transData.transform([(x, 0), (x, r)])
        low, high = sorted((floor, head))
        assert not (box.x0 - 2 < at < box.x1 + 2 and low < box.y1 and box.y0 < high)


def _links(rows):
    """Rows of (gene_name, distance, r, fdr), as `bixverse.atac.peak_to_gene`."""
    name, distance, r, fdr = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "peak_id": [f"p{i}" for i in range(len(rows))],
            "gene_id": [f"id_{n}" for n in name],
            "gene_name": name,
            "distance": distance,
            "r": r,
            "p": fdr,
            "fdr": fdr,
        }
    )


_LINKS = [
    ("LYZ", -20_000, 0.8, 0.001),
    ("LYZ", 5_000, -0.4, 0.01),
    ("LYZ", 40_000, 0.1, 0.6),
    ("OTHER", 0, 0.9, 0.001),
]


def _heads(ax):
    """(x, y) of every stem head and its colour, in drawing order."""
    return [
        ((float(x), float(y)), to_hex(c))
        for points in ax.collections
        if isinstance(points, PathCollection)
        for (x, y), c in zip(points.get_offsets(), points.get_facecolor(), strict=False)
    ]


@pytest.mark.parametrize("gene", ["LYZ", "id_LYZ"])
def test_peak_to_gene_colours_the_linked_peaks_by_sign(gene):
    drawn = peak_to_gene_plot(_links(_LINKS), gene)
    ax = drawn.ax
    assert _heads(ax) == [
        ((40.0, 0.1), HAIR),
        ((-20.0, 0.8), UP),
        ((5.0, -0.4), DOWN),
    ]
    assert "2 of 3 peaks linked at FDR < 0.05" in _texts(ax)
    (name,) = [t for t in ax.texts if t.get_text() == "LYZ"]
    assert name.get_fontstyle() == "italic"
    assert ax.get_ylim() == (pytest.approx(-0.42), 1.0)  # clear of the lowest dot
    assert _collisions(drawn.figure) == []


@pytest.mark.parametrize("side", [-1, 1])
def test_peak_to_gene_with_all_peaks_on_one_side_keeps_its_texts_apart(side):
    rows = [("LYZ", side * d, r, 0.01) for d, r in ((0, 0.5), (90_000, -0.2))]
    drawn = peak_to_gene_plot(_links(rows), "LYZ")
    texts = ("LYZ", "2 linked peaks at FDR < 0.05")
    assert not {texts, texts[::-1]} & set(_collisions(drawn.figure))
    count = next(t for t in drawn.ax.texts if "linked" in t.get_text())
    drawn.figure.canvas.draw()
    box, axes = count.get_window_extent(), drawn.ax.get_window_extent()
    assert axes.x0 - 1 <= box.x0
    assert box.x1 <= axes.x1 + 1


def test_peak_to_gene_long_name_stays_off_the_count():
    rows = [("ENSG00000257764", d, 0.5, 0.01) for d in (-240_000, 240_000)]
    rows += [("ENSG00000257764", 0, 0.1, 0.6)] * 24  # "2 of 26", a long count
    drawn = peak_to_gene_plot(_links(rows), "ENSG00000257764").size(3.5, 2.2)
    texts = ("ENSG00000257764", "2 of 26 peaks linked at FDR < 0.05")
    assert not {texts, texts[::-1]} & set(_collisions(drawn.figure))


def test_peak_to_gene_on_a_cut_table_counts_only_links():
    ax = peak_to_gene_plot(_links(_LINKS[:2]), "LYZ", feature_labels={"id_LYZ": "l"}).ax
    assert "2 linked peaks at FDR < 0.05" in _texts(ax)
    assert "l" in _texts(ax)
    ax = peak_to_gene_plot(_links(_LINKS[:1]), "LYZ").ax
    assert "1 linked peak at FDR < 0.05" in _texts(ax)
    assert ax.get_ylim() == (-0.25, 1.0)


def test_peak_to_gene_says_what_is_missing():
    with pytest.raises(ValueError, match="CD3E"):
        _ = peak_to_gene_plot(_links(_LINKS), "CD3E").ax
    with pytest.raises(ValueError, match="not in frame"):
        _ = peak_to_gene_plot(pl.DataFrame({"x": [1]}), "LYZ").ax


def test_one_group_gives_the_share_of_the_fragments_in_each_region():
    frame = pl.DataFrame(
        {
            "group": ["all"] * 6,
            "length": [146, 147, 293, 294, 441, 600],
            "fragments": [500, 300, 45, 150, 4, 1],
            "fraction": [0.5, 0.3, 0.045, 0.15, 0.004, 0.001],
        }
    )
    ax = bp.pl.fragment_length_plot(frame).ax
    assert {"free\n50%", "mono\n34%", "di\n15%"} <= set(_texts(ax))
    two = bp.pl.fragment_length_plot(_lengths(["a", "b"])).ax
    assert {"free", "mono", "di"} <= set(_texts(two))


def test_the_rule_for_a_link_has_the_threshold_asked_for():
    ax = peak_to_gene_plot(_links(_LINKS), "LYZ", fdr_threshold=0.005).ax
    assert "1 of 3 peaks linked at FDR < 0.005" in _texts(ax)


def _named(ax):
    return sorted(t for t in _texts(ax) if t.startswith("p"))


def test_n_labels_names_the_linked_peaks_of_lowest_fdr():
    plain = peak_to_gene_plot(_links(_LINKS), "LYZ").ax
    assert _named(plain) == []
    assert plain.get_ylim()[1] == 1.0
    drawn = peak_to_gene_plot(_links(_LINKS), "LYZ", n_labels=1)
    ax = drawn.ax
    assert _named(ax) == ["p0"]
    assert ax.get_ylim()[1] == 1.2
    low = ax.get_ylim()[0]
    assert max(ax.get_yticks()) <= 1 and min(ax.get_yticks()) >= low
    assert _collisions(drawn.figure) == []
    assert _named(peak_to_gene_plot(_links(_LINKS), "LYZ", n_labels=9).ax) == [
        "p0",
        "p1",
    ]
    none = peak_to_gene_plot(_links(_LINKS[2:]), "LYZ", n_labels=2).ax
    assert none.get_ylim()[1] == 1.0


def test_n_labels_needs_the_names_of_the_peaks():
    with pytest.raises(ValueError, match="peak_id"):
        _ = peak_to_gene_plot(_links(_LINKS).drop("peak_id"), "LYZ", n_labels=1).ax


def test_labelled_peaks_sit_in_a_panel():
    drawn = bp.panel(peak_to_gene_plot(_links(_LINKS), "LYZ", n_labels=2))
    assert any(t.get_text() == "p0" for t in drawn.figure.findobj(Text))


@pytest.mark.parametrize(
    ("count", "said"), [(999, "999"), (1000, "1.0k"), (999_999, "1.0M")]
)
def test_counts_round_up_to_the_next_unit(count, said):
    assert _compact(count) == said


def test_long_fragments_have_a_comma_in_the_thousands():
    drawn = bp.pl.fragment_length_plot(_lengths(["all"], n=1000))
    drawn.figure.canvas.draw()
    assert "1,000" in [t.get_text() for t in drawn.ax.get_xticklabels()]


def test_lengths_without_any_fragment_say_so():
    empty = _lengths(["a"]).with_columns(
        fragments=pl.lit(0), fraction=pl.lit(float("nan"))
    )
    with pytest.raises(ValueError, match="No fragments"):
        bp.pl.fragment_length_plot(empty).ax
