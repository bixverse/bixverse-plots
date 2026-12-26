import itertools
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
import textalloc
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch
from matplotlib.transforms import Bbox

from bixverse_plots import labels
from bixverse_plots.look import GREY, INK, UP
from bixverse_plots.pl import volcano_heatmap_plot, volcano_plot

pytestmark = pytest.mark.usefixtures("nature")


@pytest.fixture
def frame() -> pl.DataFrame:
    """One up, one down (fdr 0), two not significant, one up, one without an fdr."""
    return pl.DataFrame(
        {
            "feature_id": ["g1", "g2", "g3", "g4", "g5", "g6"],
            "log_fc": [2.0, -3.0, 0.2, -0.1, 1.5, 4.0],
            "log_cpm": [5.0, 6.0, 7.0, 8.0, 9.0, 4.0],
            "fdr": [1e-4, 0.0, 0.5, 0.9, 1e-2, None],
        }
    )


def _points(ax: Axes) -> list[np.ndarray]:
    collections = [c for c in ax.collections if isinstance(c, PathCollection)]
    collections = [c for c in collections if c.get_gid() != "named"]  # the rings
    return [np.asarray(c.get_offsets()) for c in collections]


def _labels(ax: Axes) -> list[str]:
    """The gene names: the boxed texts, not the title or the caption."""
    return [t.get_text() for t in ax.texts if t.get_bbox_patch() is not None]


def _legend_texts(ax: Axes) -> list[str]:
    legend = ax.get_legend()
    assert legend is not None
    return [t.get_text() for t in legend.get_texts()]


def test_volcano_classes(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame).ax
    assert [len(p) for p in _points(ax)] == [2, 0, 2, 1]
    assert np.isfinite(np.vstack(_points(ax))).all()


def test_only_genes_past_both_cutoffs_have_a_colour() -> None:
    genes = pl.DataFrame(
        {
            "feature_id": ["ns", "fc", "fdr_down", "fdr_up", "down", "up"],
            "log_fc": [0.2, 2.0, -0.5, 0.5, -2.0, 2.0],
            "fdr": [0.5, 0.5, 1e-3, 1e-3, 1e-5, 1e-5],
        }
    )
    ax = volcano_plot(genes).ax
    assert [len(p) for p in _points(ax)] == [4, 1, 1]
    classes = [c for c in ax.collections if c.get_gid() != "named"]
    colours = [to_hex(tuple(np.asarray(c.get_edgecolor())[0])) for c in classes]
    assert colours == ["#cfcfca", "#346b8a", "#b54c58"]  # grey, blue, red
    assert _legend_texts(ax) == ["Down (1)", "Up (1)"]
    # without a fold change cutoff the fdr alone decides
    ax = volcano_plot(genes, lfc_threshold=0).ax
    assert _legend_texts(ax) == ["Down (2)", "Up (2)"]


def test_volcano_frame(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame).ax
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert not ax.xaxis.get_gridlines()[0].get_visible()
    cutoffs = [line for line in ax.get_lines() if line.is_dashed()]
    assert len(cutoffs) == 3  # the solid lines are the label connectors
    assert all(to_hex(line.get_color()) == GREY for line in cutoffs)


def test_volcano_axis_names(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame).ax  # log_cpm marks an edgeR result, which is log2
    assert ax.get_xlabel() == r"log$_2$ fold change"
    assert ax.get_ylabel() == "\N{MINUS SIGN}log$_{10}$ FDR"
    # other methods can be natural log, so the base is not claimed
    ax = volcano_plot(frame.drop("log_cpm")).ax
    assert ax.get_xlabel() == "log fold change"


def _extent(artist: Artist) -> Bbox:
    return artist.get_window_extent()  # call after the figure has been drawn


def test_volcano_legend_and_caption(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame).ax
    figure = ax.get_figure(root=True)
    assert isinstance(figure, Figure)
    figure.canvas.draw()
    texts = {t.get_text(): t for t in ax.texts}
    caption = next(t for text, t in texts.items() if text.endswith("FDR < 0.05"))
    legend = ax.get_legend()
    assert legend is not None
    # top to bottom: legend, axes, x label, caption
    stack = [legend, ax.patch, ax.xaxis.label, caption]
    boxes = [_extent(a) for a in stack]
    assert all(a.y0 >= b.y1 - 1 for a, b in itertools.pairwise(boxes))
    inside = figure.bbox.padded(1)
    assert all(
        inside.contains(b.x0, b.y0) and inside.contains(b.x1, b.y1) for b in boxes
    )
    assert _extent(caption).x1 == pytest.approx(ax.bbox.x1, abs=2)


def test_volcano_y_axis_starts_just_under_zero(frame: pl.DataFrame) -> None:
    low, high = volcano_plot(frame).ax.get_ylim()
    assert -0.3 < low < 0 and high > 4.4  # the tallest gene is at 4, plus label room


def _footer(ax: Axes) -> str:
    """The note under the axes."""
    (footer,) = [t.get_text() for t in ax.texts if not t.get_bbox_patch()]
    return footer


def test_footer_gives_the_total_and_the_fdr_cutoff(frame: pl.DataFrame) -> None:
    # the gene without an fdr is not drawn
    assert _footer(volcano_plot(frame).ax) == "5 genes, FDR < 0.05"


def test_an_fdr_of_zero_is_marked(frame: pl.DataFrame) -> None:
    triangles = _points(volcano_plot(frame).ax)[3:]
    assert [p.tolist() for p in triangles] == [[pytest.approx([-3.0, 4.0])]]


def test_gene_names_are_italic_and_no_text_is_above_7_pt(
    frame: pl.DataFrame,
) -> None:
    ax = volcano_plot(frame).ax
    assert {t.get_fontstyle() for t in ax.texts if t.get_bbox_patch()} == {"italic"}
    legend = ax.get_legend()
    assert legend is not None
    every = [*ax.texts, *legend.get_texts(), ax.xaxis.label, ax.yaxis.label]
    assert {t.get_fontsize() for t in every} == {5, 6, 7}


def _leader_crossings(ax: Axes) -> int:
    figure = ax.get_figure(root=True)
    assert isinstance(figure, Figure)
    figure.canvas.draw()
    lines = [
        ax.transData.transform(line.get_xydata())
        for line in ax.get_lines()
        if not line.is_dashed()
    ]

    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return sum(
        side(a[0], a[1], b[0]) != side(a[0], a[1], b[1])
        and side(b[0], b[1], a[0]) != side(b[0], b[1], a[1])
        for a, b in itertools.combinations(lines, 2)
    )


def _cloud(seed: int) -> pl.DataFrame:
    n = 5_000
    rng = np.random.default_rng(seed)
    change = rng.standard_t(3, n)
    return pl.DataFrame(
        {
            "feature_id": [f"GENE{i}" for i in range(n)],
            "log_fc": change,
            "fdr": 10.0 ** -(np.abs(change) * rng.uniform(0, 3, n)),
        }
    )


# DejaVu Sans ships with matplotlib, so it lays out the same on every machine;
# 8, 12, 26 and 40 are data sets where one pass of the label placing is not enough
@pytest.mark.parametrize("font", [None, "DejaVu Sans"])
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 8, 12, 26, 40])
def test_connectors_do_not_cross(seed: int, font: str | None) -> None:
    with mpl.rc_context({"font.sans-serif": [font]} if font else {}):
        assert _leader_crossings(volcano_plot(_cloud(seed), n_genes=10).ax) == 0


def test_a_connector_left_under_a_box_is_announced() -> None:
    # it seems to start at the box it passes, so the reader takes the wrong dot
    with mpl.rc_context({"font.sans-serif": ["DejaVu Sans"]}):
        with pytest.warns(UserWarning, match=r"\d line\(s\) cross"):
            volcano_plot(_cloud(3), n_genes=10).ax
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            volcano_plot(_cloud(1), n_genes=10).ax


@pytest.mark.parametrize(("score", "placings"), [(0, 1), (5, 1), (100, 3)])
def test_boxes_are_placed_again_only_for_crossings(
    monkeypatch: pytest.MonkeyPatch, frame: pl.DataFrame, score: int, placings: int
) -> None:
    # a line under a box is not worth pushing every name further from its dot
    calls = []
    allocate = textalloc.allocate
    monkeypatch.setattr(
        textalloc, "allocate", lambda *a, **k: calls.append(1) or allocate(*a, **k)
    )
    monkeypatch.setattr(labels, "_untangle", lambda *_, **__: score)
    volcano_plot(frame).ax
    assert len(calls) == placings


def test_fold_change_threshold(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame, lfc_threshold=1.8).ax
    assert [len(p) for p in _points(ax)] == [3, 0, 1, 1]


def test_labels_the_most_significant_each_way(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame, n_genes=1).ax
    assert _labels(ax) == ["g2", "g1"]
    edges = [t.get_bbox_patch() for t in ax.texts]
    colours = [to_hex(p.get_edgecolor()) for p in edges if p is not None]
    assert colours == ["#346b8a", "#b54c58"]  # blue down, red up


def test_five_up_and_five_down_by_default() -> None:
    # 30 significant genes each way; the lower the number, the smaller the fdr
    up, down = [f"u{i:02d}" for i in range(30)], [f"d{i:02d}" for i in range(30)]
    many = pl.DataFrame(
        {
            "feature_id": up + down,
            "log_fc": [2 + i / 10 for i in range(30)]
            + [-2 - i / 10 for i in range(30)],
            "log_cpm": [float(i % 15) for i in range(60)],
            # down genes are all less significant than up genes
            "fdr": [10.0 ** (i - 80) for i in range(30)]
            + [10.0 ** (i - 40) for i in range(30)],
        }
    )
    _, ax = plt.subplots(figsize=(183 / 25.4, 150 / 25.4))
    volcano_plot(many, ax=ax).ax
    assert sorted(_labels(ax)) == sorted(up[:5] + down[:5])


def test_nothing_significant_labels_nothing(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame.with_columns(fdr=pl.lit(0.9))).ax
    assert not _labels(ax)
    assert [len(p) for p in _points(ax)] == [6, 0, 0]


def test_highlight_labels_only_those(frame: pl.DataFrame) -> None:
    assert _labels(volcano_plot(frame, highlight=["g3"]).ax) == ["g3"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"fdr": "padj"}, "padj"), ({"highlight": ["nope"]}, "nope")],
)
def test_bad_input_raises(frame: pl.DataFrame, kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        volcano_plot(frame, **kwargs).ax


def test_large_frames_are_rasterised() -> None:
    n = 20_000
    rng = np.random.default_rng(1)
    big = pl.DataFrame(
        {
            "feature_id": [f"g{i}" for i in range(n)],
            "log_fc": rng.normal(0, 1, n),
            "fdr": rng.uniform(0, 1, n) ** 4,
        }
    )
    ax = volcano_plot(big, n_genes=10).ax
    assert all(c.get_rasterized() for c in ax.collections)
    assert len(_labels(ax)) == 20


def _box_distance(ax: Axes, cloud: pl.DataFrame) -> list[float]:
    """Points from each gene's dot to the nearest edge of its name box."""
    figure = ax.get_figure(root=True)
    assert isinstance(figure, Figure)
    figure.canvas.draw()
    where = {
        g: (c, -np.log10(f))
        for g, c, f in cloud.select("feature_id", "log_fc", "fdr").iter_rows()
    }
    distances = []
    for text in ax.texts:
        if (patch := text.get_bbox_patch()) is None:
            continue
        box = patch.get_window_extent()
        x, y = ax.transData.transform(where[text.get_text()])
        dx, dy = max(box.x0 - x, 0, x - box.x1), max(box.y0 - y, 0, y - box.y1)
        distances.append(float(np.hypot(dx, dy)) * 72 / figure.dpi)
    return distances


@pytest.mark.parametrize("seed", range(1, 21))
def test_the_default_labels_sit_close_on_the_default_figure(seed: int) -> None:
    """A volcano-shaped cloud: no label may cover a point or another label."""
    n = 5_000
    rng = np.random.default_rng(seed)
    change = rng.standard_t(3, n)
    cloud = pl.DataFrame(
        {
            "feature_id": [f"GENE{i}" for i in range(n)],
            "log_fc": change,
            "log_cpm": rng.gamma(4, 1.5, n),
            "fdr": 10.0 ** -(np.abs(change) * rng.uniform(0, 3, n)),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # a connector under a box is announced too, and may be left here
        warnings.filterwarnings("ignore", r"\d+ line\(s\) cross")
        ax = volcano_plot(cloud).ax
    figure = ax.get_figure(root=True)
    assert isinstance(figure, Figure)
    assert figure.get_size_inches() * 25.4 == pytest.approx([120, 105])
    assert len(_labels(ax)) == 10
    assert np.median(_box_distance(ax, cloud)) < 12
    # the boxes keep some air between each other
    pad = 0.5 * figure.dpi / 72
    boxes = [
        patch.get_window_extent().padded(pad)
        for t in ax.texts
        if (patch := t.get_bbox_patch()) is not None
    ]
    assert not any(a.overlaps(b) for a, b in itertools.combinations(boxes, 2))


@pytest.mark.parametrize(("kwargs", "size"), [({}, 5), ({"label_size": 7}, 7)])
def test_label_size(frame: pl.DataFrame, kwargs: dict, size: int) -> None:
    ax = volcano_plot(frame, **kwargs).ax
    assert {t.get_fontsize() for t in ax.texts if t.get_bbox_patch()} == {size}


def _outlier_frame() -> pl.DataFrame:
    """Significant genes within -3 and 2; two non-significant genes far outside."""
    return pl.DataFrame(
        {
            "feature_id": ["g1", "g2", "g3", "far_down", "far_up"],
            "log_fc": [2.0, -3.0, 0.2, -40.0, 25.0],
            "log_cpm": [5.0, 6.0, 7.0, 8.0, 9.0],
            "fdr": [1e-4, 1e-6, 0.5, 0.9, 0.8],
        }
    )


def test_fold_change_axis_ends_at_the_significant_genes() -> None:
    ax = volcano_plot(_outlier_frame(), n_genes=0).ax
    low, high = ax.get_xlim()
    # each side just past its own most extreme significant gene (-3 and 2)
    assert -3.5 < low < -3 and 2 < high < 2.5
    # the two outliers are still drawn, as triangles on the edges
    edge = np.vstack(_points(ax)[3:])[:, 0]
    assert sorted(edge.tolist()) == pytest.approx([low, high])


def test_axis_is_left_alone_when_nothing_is_significant() -> None:
    ax = volcano_plot(_outlier_frame().with_columns(fdr=pl.lit(0.9))).ax
    low, high = ax.get_xlim()
    assert low < -40 and high > 25
    assert len(_points(ax)) == 3


@pytest.mark.parametrize(("threshold", "reach"), [(1.0, 1.0), (2.0, 2.0)])
def test_a_side_with_nothing_significant_keeps_the_threshold_in_view(
    threshold: float, reach: float
) -> None:
    up_only = _outlier_frame().filter(pl.col("feature_id") != "g2")
    low, high = volcano_plot(up_only, lfc_threshold=threshold, n_genes=0).ax.get_xlim()
    assert -1.5 * reach < low < -reach and 2 < high < 2.5


def test_feature_labels_rename_genes_and_keep_the_rest(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame, feature_labels={"g2": "short"}).ax
    assert sorted(_labels(ax)) == ["g1", "g5", "short"]


def test_the_x_axis_makes_room_for_the_names(frame: pl.DataFrame) -> None:
    named = volcano_plot(frame).ax.get_xlim()
    bare = volcano_plot(frame, n_genes=0).ax.get_xlim()
    assert named[0] < bare[0] and named[1] > bare[1]


def test_the_fdr_cutoff_stays_in_view_when_no_gene_reaches_it(
    frame: pl.DataFrame,
) -> None:
    ax = volcano_plot(frame.with_columns(fdr=pl.lit(0.5))).ax
    assert ax.get_ylim()[1] > -np.log10(0.05)


def test_another_p_value_column_is_not_called_fdr(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame.rename({"fdr": "p_value"}), fdr="p_value").ax
    shown = _legend_texts(ax) + [t.get_text() for t in ax.texts] + [ax.get_ylabel()]
    assert not [t for t in shown if "FDR" in t]
    assert any("p_value < 0.05" in t for t in shown)


def test_ensembl_suffixes_are_dropped_from_names_unless_that_merges_two_genes(
    frame: pl.DataFrame,
) -> None:
    ids = ["CLEC5A_ENSG00000258227", "TBCE", "TBCE_ENSG00000284770", "g4", "g5", "g6"]
    table = frame.with_columns(feature_id=pl.Series(ids))
    names = _labels(volcano_plot(table, highlight=ids[:3]).ax)
    assert sorted(names) == ["CLEC5A", "TBCE", "TBCE_ENSG00000284770"]
    given = {ids[0]: "mine"}
    ax = volcano_plot(table, highlight=ids[:1], feature_labels=given).ax
    assert _labels(ax) == ["mine"]


def test_the_footer_is_grey_so_that_the_data_leads(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame).ax
    (note,) = [t for t in ax.texts if "FDR <" in t.get_text()]
    assert to_hex(note.get_color()) == GREY


def test_a_named_gene_has_a_ring_around_its_point(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame, highlight=["g1"]).ax
    (ring,) = [c for c in ax.collections if c.get_gid() == "named"]
    assert np.asarray(ring.get_offsets()).tolist() == [[2.0, pytest.approx(4.0)]]
    assert to_hex(tuple(np.asarray(ring.get_edgecolor())[0])) == INK


def test_volcano_names_the_group_higher_on_each_side(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame, groups=("ctrl", "stim")).ax
    ax.figure.canvas.draw()
    sides = {t.get_text(): t for t in ax.texts if "Higher in" in t.get_text()}
    left, right = sorted(sides.values(), key=lambda t: t.get_window_extent().x0)
    assert "ctrl" in left.get_text() and "stim" in right.get_text()
    assert not any("Higher in" in t.get_text() for t in volcano_plot(frame).ax.texts)


def test_volcano_long_group_names_stay_off_the_note(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame, groups=("untreated control", "interferon beta")).ax
    ax.figure.canvas.draw()
    sides = [_extent(t) for t in ax.texts if "Higher in" in t.get_text()]
    (note,) = [_extent(t) for t in ax.texts if "FDR <" in t.get_text()]
    assert len(sides) == 2 and not any(side.overlaps(note) for side in sides)


def test_an_fdr_of_zero_stands_above_the_fdr_line() -> None:
    genes = pl.DataFrame(
        {
            "feature_id": ["a", "b", "c", "d"],
            "log_fc": [2.0, -2.0, 0.2, -0.1],
            "fdr": [0.0, 0.0, 0.3, 0.8],
        }
    )
    heights = np.vstack(_points(volcano_plot(genes).ax)[3:])[:, 1]
    assert (heights >= -np.log10(0.05)).all()


def test_a_named_triangle_gets_no_ring(frame: pl.DataFrame) -> None:
    ax = volcano_plot(frame, highlight=["g1", "g2"]).ax  # g2 has an fdr of 0
    ring = next(c for c in ax.collections if c.get_gid() == "named")
    assert sorted(ring.get_sizes()) == [0, 9]


def test_volcano_heatmap_plot_links_every_named_gene_to_its_own_row():
    res = pl.DataFrame(
        {
            "feature_id": ["A", "B", "C", "D", "E"],
            "log_fc": [3.0, -4.0, 2.0, 0.1, -2.0],
            "fdr": [1e-9, 1e-8, 1e-7, 0.9, 1e-3],
        }
    )
    by_type = pl.DataFrame(
        {
            "cell_type": ["T", "T", "T", "NK", "NK"],
            "feature_id": ["A", "B", "E", "A", "D"],
            "log_fc": [2.5, -3.0, -1.0, 5.0, 1.0],
            "pct_exp": [50.0, 25.0, 10.0, 80.0, 5.0],
        }
    )
    figure = volcano_heatmap_plot(res, by_type, pct="pct_exp", n_genes=2).figure
    _, _, names, dots = figure.axes[:4]
    texts = sorted(names.texts, key=lambda t: t.get_position()[1])
    # up on top, then down; D passes no cutoff and is not named
    assert {t.get_text() for t in texts[:2]} == {"A", "C"}
    assert {t.get_text() for t in texts[2:]} == {"B", "E"}
    # every line runs from the point of its gene to the row of its name
    at = dict(
        zip(
            "ABCDE", zip(res["log_fc"], -np.log10(res["fdr"]), strict=True), strict=True
        )
    )
    links = [a for a in figure.artists if isinstance(a, ConnectionPatch)]
    assert len(links) == 8  # to the shoulder, then flat to the name
    for link, flat in zip(links[::2], links[1::2], strict=True):
        assert link.xy2 == flat.xy1
        name = next(t for t in texts if t.get_position()[1] == flat.xy2[1])
        np.testing.assert_allclose(link.xy1, at[name.get_text()])
    # with `pct`, the dots of a row are those of its gene
    row = {t.get_text(): t.get_position()[1] for t in texts}
    drawn = dots.collections[0]
    spot = {
        tuple(p): v
        for p, v in zip(
            np.asarray(drawn.get_offsets()).tolist(),
            np.asarray(drawn.get_array()),
            strict=True,
        )
    }
    assert spot == {
        (0, row["A"]): 5.0, (1, row["A"]): 2.5, (1, row["B"]): -3.0, (1, row["E"]): -1.0
    }  # fmt: skip
    assert any("not tested" in t.get_text() for t in dots.texts)

    # without it, tiles: the same values, and a hole where there is none
    tiles = volcano_heatmap_plot(res, by_type, n_genes=2).figure.axes[3]
    values = np.ma.filled(tiles.collections[0].get_array(), np.nan)
    np.testing.assert_array_equal(values[int(row["A"])], [5.0, 2.5])
    np.testing.assert_array_equal(values[int(row["B"])], [np.nan, -3.0])

    # without the groups: the volcano and the names, selected genes, grey if not passing
    figure = volcano_heatmap_plot(res, highlight=["D", "A"]).figure
    assert len(figure.axes) == 3
    colours = {t.get_text(): t.get_color() for t in figure.axes[2].texts}
    assert colours == {"A": UP, "D": GREY}

    with pytest.raises(ValueError, match="highlight"):
        volcano_heatmap_plot(res, lfc_threshold=10)
    with pytest.raises(ValueError, match="by_group"):
        volcano_heatmap_plot(res, by_type.drop("cell_type"))
    for wrong in (200.0, None, np.nan):
        table = by_type.with_columns(pct_exp=pl.lit(wrong, dtype=pl.Float64))
        with pytest.raises(ValueError, match="percent"):
            volcano_heatmap_plot(res, table, pct="pct_exp")
    with pytest.raises(ValueError, match="needs `by_group`"):
        volcano_heatmap_plot(res, pct="pct_exp")
    with pytest.raises(ValueError, match="more than one"):
        volcano_heatmap_plot(res, pl.concat([by_type, by_type]))

    # the option reaches the points, and the default still depends on their number
    for plot in (volcano_plot, volcano_heatmap_plot):
        points = plot(res, rasterized=True).figure.axes[0].collections
        assert points[0].get_rasterized()
        assert not plot(res).figure.axes[0].collections[0].get_rasterized()


def test_volcano_heatmap_lines_of_one_colour_do_not_cross() -> None:
    rng = np.random.default_rng(0)
    change = rng.normal(0, 1.5, 2_000)
    res = pl.DataFrame(
        {
            "feature_id": [f"g{i}" for i in range(2_000)],
            "log_fc": change,
            "fdr": 10 ** -(np.abs(change) * rng.uniform(0, 4, 2_000)),
        }
    )
    figure = volcano_heatmap_plot(res, n_genes=30).figure
    figure.canvas.draw()
    links = [a for a in figure.artists if isinstance(a, ConnectionPatch)][::2]
    ends = []
    for link in links:
        path = np.asarray(link.get_path().vertices)
        ends.append((link.get_edgecolor(), path[0], path[-1]))

    def side(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    for (one, a, b), (other, c, d) in itertools.combinations(ends, 2):
        if np.allclose(one, other):
            assert not (
                side(a, b, c) != side(a, b, d) and side(c, d, a) != side(c, d, b)
            )


@pytest.mark.parametrize("plot", [volcano_plot, volcano_heatmap_plot])
def test_a_negative_number_of_genes_is_refused(frame: pl.DataFrame, plot) -> None:
    # it would name all but that many genes, and place labels for minutes
    with pytest.raises(ValueError, match="n_genes"):
        plot(frame, n_genes=-1).figure


def test_one_gene_is_not_a_tile_as_tall_as_the_plot(frame: pl.DataFrame) -> None:
    by_type = pl.DataFrame({"cell_type": ["T"], "feature_id": ["g1"], "log_fc": [1.0]})
    figure = volcano_heatmap_plot(frame, by_type, highlight="g1").figure
    names, tiles = figure.axes[2:4]
    assert abs(np.diff(tiles.get_ylim())[0]) == 6  # rows, of which one is drawn
    assert names.get_ylim() == tiles.get_ylim()
    assert names.texts[0].get_position()[1] == 0
    assert tiles.get_xticklabels()[0].get_rotation() == 90
