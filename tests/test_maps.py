import itertools
import time
from types import SimpleNamespace

import bixverse as bv
import numpy as np
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.legend import Legend

from bixverse_plots import lineage_colours, panel
from bixverse_plots.look import PALE
from bixverse_plots.maps import _bend, _name_nodes
from bixverse_plots.pl import (
    embedding_plot,
    feature_plot,
    paga_plot,
)

pytestmark = pytest.mark.usefixtures("nature")

LINEAGES = {"Lymphoid": ["T", "B"], "Myeloid": ["Mono", "DC"]}
N = 480


def _strings(ax: Axes) -> list[str]:
    ax.figure.canvas.draw()
    return [t.get_text() for t in [*ax.texts, *ax.get_yticklabels()] if t.get_text()]


def test_embedding_has_every_cell_in_its_colour(sc) -> None:
    ax = embedding_plot(sc, "pca", "cell_type", lineages=LINEAGES).ax
    (points,) = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert len(points.get_offsets()) == N
    colours = lineage_colours(LINEAGES)
    faces = [to_hex(tuple(c)) for c in np.asarray(points.get_facecolor())]
    counts = dict(sc.obs()["cell_type"].value_counts().iter_rows())
    assert {f: faces.count(f) for f in set(faces)} == {
        colours[t]: n for t, n in counts.items()
    }
    legend = ax.get_legend()
    assert legend is not None  # in the order of the lineages
    shown = [t.get_text().split(" ")[0] for t in legend.get_texts()]
    assert shown == ["T", "B", "Mono"]
    assert f"{N} cells" in _strings(ax)
    assert "pca1" not in _strings(ax) and "PCA1" in _strings(ax)


def test_embedding_of_a_number_has_a_colour_bar(sc) -> None:
    ax = embedding_plot(sc, "pca", "lib_size").ax
    assert len(ax.figure.axes) == 2 or ax.child_axes


def test_gene_maps_have_one_panel_per_gene_and_the_share_of_cells(sc) -> None:
    axes = feature_plot(sc, ["g0", "g25"], "pca").ax
    assert len(axes) == 2
    values = bv.pl.extract_gene_expression(sc, ["g0"])["g0"].to_numpy()
    share = f"{100 * (values > 0).mean():.0f}% of cells"
    assert share in _strings(axes[0])
    with pytest.raises(Exception, match="matched"):
        feature_plot(sc, ["nope"], "pca").ax


def test_paga_draws_a_node_per_cell_type(sc) -> None:
    paga = bv.traj.run_paga(sc, "cell_type", verbose=0)
    assert paga is not None
    ax = paga_plot(sc, paga, embedding="pca", lineages=LINEAGES, labels=True).ax
    nodes = [c for c in ax.collections if isinstance(c, PathCollection)][-1]
    assert len(nodes.get_offsets()) == 3
    assert {"T", "B", "Mono"} <= set(_strings(ax))
    legend = ax.get_legend()
    assert legend is not None
    counts = dict(sc.obs()["cell_type"].value_counts().iter_rows())
    entries = [t.get_text() for t in legend.get_texts()]
    assert f"T ({counts['T']:,})" in entries
    assert "PAGA" not in " ".join(_strings(ax))  # a plot does not name its tool


def _points(ax: Axes) -> list[PathCollection]:
    return [c for c in ax.collections if isinstance(c, PathCollection)]


def _frame(**genes: list[float]) -> pl.DataFrame:
    """What `extract_feature_plot_data` gives, on a grid of cells."""
    n = len(next(iter(genes.values())))
    return pl.concat(
        pl.DataFrame(
            {
                "cell_id": [f"c{i}" for i in range(n)],
                "dim_1": [float(i % 10) for i in range(n)],
                "dim_2": [float(i // 10) for i in range(n)],
                "gene": [gene] * n,
                "expression": values,
            }
        )
        for gene, values in genes.items()
    )


def test_gene_maps_give_every_point_one_size() -> None:
    frame = _frame(many=[1.0] * 10_000, few=[1.0] * 100 + [0.0] * 9_900)
    axes = feature_plot(frame, ["many", "few"]).ax
    sizes = {float(s) for ax in axes for c in _points(ax) for s in c.get_sizes()}
    assert len(sizes) == 1


def test_points_cover_the_same_share_of_a_large_and_a_small_map() -> None:
    frame = _frame(gene=[1.0] * 20_000)
    small = _points(feature_plot(frame, ["gene"]).ax[0])[0].get_sizes()[0]
    cells = frame.with_columns(cell_type=pl.lit("T"))
    large = _points(embedding_plot(cells, "umap", "cell_type").ax)[0].get_sizes()[0]
    assert large / small == pytest.approx((2.9 / 1.8) ** 2)


def test_gene_maps_take_a_frame_and_labels() -> None:
    frame = _frame(ENSG1=[0.0] * 90 + [2.0] * 10, ENSG2=[0.0] * 100)
    labels = {"ENSG1": "CD3D", "ENSG2": "MS4A1"}
    plot = feature_plot(frame, ["ENSG1", "ENSG2"], feature_labels=labels)
    first, second = plot.ax
    assert {"CD3D", "10% of cells"} <= set(_strings(first))
    assert {"MS4A1", "0% of cells"} <= set(_strings(second))
    (kept,) = feature_plot(frame, ["ENSG2"], feature_labels={"ENSG1": "x"}).ax
    assert "ENSG2" in _strings(kept)
    with pytest.raises(ValueError, match="nope"):
        feature_plot(frame, ["nope"]).ax


def test_gene_maps_of_a_rare_gene_do_not_say_none() -> None:
    frame = _frame(a=[0.0] * 999 + [1.0])
    (ax,) = feature_plot(frame, ["a"]).ax
    assert "<1% of cells" in _strings(ax)


def test_gene_maps_of_a_common_gene_do_not_say_all() -> None:
    frame = _frame(a=[0.0] + [1.0] * 999)
    (ax,) = feature_plot(frame, ["a"]).ax
    assert ">99% of cells" in _strings(ax)


def test_gene_maps_can_share_one_colour_scale() -> None:
    frame = _frame(high=[0.0] * 50 + [8.0] * 50, low=[0.0] * 50 + [2.0] * 50)
    axes = feature_plot(frame, ["high", "low"], scale_mode="shared").ax
    shown = [np.asarray(_points(ax)[-1].get_array()) for ax in axes]
    assert shown[0].max() == 8 and shown[1].max() == 2
    assert {_points(ax)[-1].get_clim() for ax in axes} == {(0.0, 8.0)}


def test_gene_maps_in_as_many_columns_as_asked(sc) -> None:
    axes = feature_plot(sc, ["g0", "g25", "g45"], "pca", ncol=1).ax
    spots = [ax.get_subplotspec() for ax in axes]
    assert [s.rowspan.start for s in spots] == [0, 1, 2]


@pytest.mark.parametrize(
    ("genes", "ncol", "grid"), [(3, None, (1, 3)), (4, None, (2, 2)), (4, 3, (2, 3))]
)
def test_four_gene_maps_stand_two_by_two_unless_told(genes, ncol, grid) -> None:
    frame = _frame(**{f"g{i}": [1.0] * 20 for i in range(genes)})
    axes = feature_plot(frame, [f"g{i}" for i in range(genes)], ncol=ncol).ax
    assert axes[0].get_subplotspec().get_gridspec().get_geometry() == grid


def _fill(ax: Axes) -> tuple[float, float]:
    """Share of the axes that the cells span, across and up."""
    ax.figure.canvas.draw()
    xy = ax.transAxes.inverted().transform(
        ax.transData.transform(_points(ax)[0].get_offsets())
    )
    width, height = np.ptp(xy, axis=0)
    return float(width), float(height)


def _under_arrows(ax: Axes) -> int:
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    reach = 11 / 25.4 * ax.figure.get_figure(root=True).dpi
    pixels = ax.transData.transform(_points(ax)[0].get_offsets()) - (box.x0, box.y0)
    return int((pixels < reach).all(axis=1).sum())


@pytest.mark.parametrize("stretch", [1.0, 1.6, 0.65])
def test_a_map_is_as_wide_as_its_cells_and_leaves_the_arrows_free(stretch) -> None:
    rng = np.random.default_rng(1)
    frame = pl.DataFrame(
        {
            "dim_1": rng.uniform(0, stretch, 2_000),
            "dim_2": rng.uniform(0, 1, 2_000),
            "kind": rng.choice(["a", "b"], 2_000),
        }
    )
    ax = embedding_plot(frame, "umap", "kind").ax
    assert min(_fill(ax)) > 0.75
    assert _under_arrows(ax) == 0


def test_a_map_of_no_cells_says_so() -> None:
    frame = pl.DataFrame(
        {"dim_1": [0.0], "dim_2": [0.0], "kind": [None]},
        schema_overrides={"kind": pl.String},
    )
    with pytest.raises(ValueError, match="No cells"):
        embedding_plot(frame, "umap", "kind").ax


def test_paga_names_are_off_the_nodes_the_lines_and_each_other(sc) -> None:
    paga = bv.traj.run_paga(sc, "sample", verbose=0)
    assert paga is not None
    ax = paga_plot(sc, paga, embedding="pca", threshold=0.0, labels=True).ax
    ax.figure.canvas.draw()
    names = [t for t in ax.texts if t.get_text() in set(sc.obs()["sample"])]
    boxes = [t.get_window_extent() for t in names]
    assert len(boxes) == 8
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])
    nodes = _points(ax)[-1]
    centres = ax.transData.transform(nodes.get_offsets())
    pt = ax.figure.dpi / 72
    radii = np.sqrt(nodes.get_sizes()) / 2 * pt
    (lines,) = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert len(lines.get_segments()) > 0
    along = np.linspace(0, 1, 200)[:, None]
    path = [
        a + along * (b - a)
        for line in lines.get_segments()
        for a, b in itertools.pairwise(line)
    ]
    path = ax.transData.transform(np.concatenate(path))
    for box in boxes:
        assert not box.count_contains(path)
        for centre, radius in zip(centres, radii, strict=True):
            near = np.clip(centre, box.min, box.max)
            assert np.hypot(*(near - centre)) >= radius
    assert max(lines.get_linewidths()) <= 3


def _inside(ax: Axes, artist) -> bool:
    ax.figure.canvas.draw()
    box = artist.get_tightbbox()
    return bool(box.x0 >= -1 and box.x1 <= ax.figure.bbox.width + 1)


def test_many_long_names_stay_on_the_figure() -> None:
    rng = np.random.default_rng(1)
    frame = pl.DataFrame(
        {
            "dim_1": rng.uniform(0, 1, 2_000),
            "dim_2": rng.uniform(0, 1, 2_000),
            "kind": [f"a rather long cell state name number {i % 25:02d}"
                     for i in range(2_000)],
        }
    )  # fmt: skip
    for labels in (False, True):  # True numbers the legend, which widens it
        ax = embedding_plot(frame, "umap", "kind", labels=labels).ax
        legend = ax.get_legend()
        assert legend is not None
        assert _inside(ax, legend)


def test_the_title_of_a_colour_bar_stays_on_the_figure() -> None:
    column = "a_very_long_obs_column_name_of_forty_ch"
    frame = pl.DataFrame(
        {"dim_1": [0.0, 1.0, 2.0], "dim_2": [0.0, 1.0, 0.0], column: [1.0, 2.0, 3.0]}
    )
    ax = embedding_plot(frame, "umap", column).ax
    assert _inside(ax, ax.child_axes[0])


def test_a_map_of_a_number_counts_only_the_cells_it_draws() -> None:
    frame = pl.DataFrame(
        {
            "dim_1": [0.0, 1.0, 2.0],
            "dim_2": [0.0, 1.0, 0.0],
            "v": [1.0, float("nan"), 2],
        }
    )
    ax = embedding_plot(frame, "umap", "v").ax
    assert "2 cells; 1 without v not shown" in _strings(ax)
    assert len(np.asarray(_points(ax)[0].get_offsets())) == 2


def test_gene_maps_need_a_column() -> None:
    with pytest.raises(ValueError, match="ncol"):
        feature_plot(_frame(a=[1.0] * 20), ["a"], ncol=0).ax


def test_paga_names_many_clusters_quickly() -> None:
    xy = np.random.default_rng(2).uniform(0, 10, (20, 2))
    i, j = np.triu_indices(20, 1)
    segments = np.stack([xy[i], xy[j]], axis=1)
    ax = Figure(figsize=(4, 3)).subplots()
    ax.set(xlim=(-1, 11), ylim=(-1, 11))
    start = time.perf_counter()
    _name_nodes(
        ax, xy, np.full(20, 4.0), [f"c{k}" for k in range(20)],
        segments, np.ones(len(segments)),
    )  # fmt: skip
    assert time.perf_counter() - start < 5
    assert len([t for t in ax.texts if t.get_text()]) == 20


def test_a_connection_goes_round_a_node_it_does_not_join() -> None:
    xy = np.array([(0.0, 0.0), (10.0, 0.0), (6.0, -0.05)])
    ax = Figure(figsize=(4, 3)).subplots()
    ax.set(xlim=(-1, 11), ylim=(-5, 5))
    segments = np.array([[xy[0], xy[1]], [xy[0], xy[2]]])
    through, short = _bend(ax, xy, np.full(3, 4.0), segments, np.ones(2))
    np.testing.assert_allclose(through[[0, -1]], xy[:2])  # still joins its own two
    path = ax.transData.transform(through)
    third = ax.transData.transform(xy[2])
    pt = ax.figure.dpi / 72
    assert np.linalg.norm(path - third, axis=1).min() > 5.5 * pt
    assert through[:, 1].max() > 0 and len(short) == 2  # away from the node


def test_paga_says_connectivity_once_and_darkens_with_it(sc) -> None:
    paga = bv.traj.run_paga(sc, "sample", verbose=0)
    assert paga is not None
    ax = paga_plot(sc, paga, embedding="pca", threshold=0.0).ax
    types = ax.get_legend()
    assert types is not None
    (key,) = [c for c in ax.get_children() if isinstance(c, Legend) and c != types]
    assert key.get_title().get_text() == "Connectivity"
    assert [t.get_text() for t in key.get_texts()] == ["0.2", "0.6", "1"]
    assert not {"Connectivity", "0.2"} & {t.get_text() for t in types.get_texts()}
    (lines,) = [c for c in ax.collections if isinstance(c, LineCollection)]
    order = np.argsort(lines.get_linewidths())
    light = np.asarray(lines.get_colors())[order, :3].sum(axis=1)
    assert (np.diff(light) <= 1e-9).all() and light[0] > light[-1]


def test_a_panel_writes_the_types_of_a_map_and_its_paga_graph_once(sc) -> None:
    paga = bv.traj.run_paga(sc, "cell_type", verbose=0)
    assert paga is not None
    over = embedding_plot(sc, "pca", "cell_type")
    left, right = panel(over, paga_plot(sc, paga, embedding="pca")).ax
    assert left.get_legend() is None and right.get_legend() is not None


def test_a_gene_with_its_own_scale_has_its_own_bar() -> None:
    frame = _frame(a=[1.0, 2.0, 3.0, 4.0] * 5, b=[2.0, 0.0] * 10, none=[0.0] * 20)
    both = feature_plot(frame, ["a", "b"]).ax
    assert _bars(both) == [("", ["0", "4"]), ("Expression", ["0", "2"])]
    # the name of the scale goes to the last bar of the first row that has one
    lost = feature_plot(frame, ["a", "none", "b"], ncol=2).ax
    assert _bars(lost) == [("Expression", ["0", "4"]), ("", ["0", "2"])]


def test_the_bar_of_a_map_stays_clear_of_the_next_map() -> None:
    frame = _frame(a=[12.5] * 20, b=[2.0] * 20)
    axes = feature_plot(frame, ["a", "b"]).ax
    axes[0].figure.canvas.draw()
    label = axes[0].child_axes[0].get_yticklabels()[-1].get_window_extent()
    assert label.x1 < axes[1].get_window_extent().x0


def test_the_top_tick_of_the_gene_colour_bar_stays_below_its_title() -> None:
    frame = _frame(a=[1.0, 2.0, 3.0, 4.0] * 5, b=[2.0, 0.0] * 10)
    bar = feature_plot(frame, ["a", "b"]).ax[1].child_axes[0]
    bar.figure.canvas.draw()
    top = bar.get_yticklabels()[-1].get_window_extent()
    assert not top.overlaps(bar.title.get_window_extent())


@pytest.mark.parametrize("genes", [["a"], ["a", "b"]])
def test_the_colour_bar_label_has_a_margin(genes) -> None:
    rng = np.random.default_rng(0)
    xy = rng.normal(size=(200, 2))
    frame = pl.concat(
        pl.DataFrame(
            {"gene": g, "dim_1": xy[:, 0], "dim_2": xy[:, 1], "expression": 1.0}
        )
        for g in genes
    )
    figure = (plot := feature_plot(frame, genes)).figure
    figure.canvas.draw()
    label = plot.ax[-1].child_axes[0].get_yticklabels()[-1].get_window_extent()
    assert (figure.bbox.x1 - label.x1) * 72 / figure.dpi > 2


def _unlabelled(column: str) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    xy = rng.normal(size=(900, 2))
    return pl.DataFrame(
        {"dim_1": xy[:, 0], "dim_2": xy[:, 1], column: ["T", "B", None] * 300}
    )


def test_a_map_says_how_many_cells_have_no_label() -> None:
    ax = embedding_plot(_unlabelled("cell_type"), "umap", "cell_type").ax
    assert "600 cells; 300 without cell type not shown" in _strings(ax)


def test_the_count_of_cells_left_out_neither_leaves_nor_shrinks_the_map() -> None:
    column = "a_very_long_obs_column_name_of_forty_ch"
    frame = _unlabelled(column)
    full, short = (
        embedding_plot(f, "umap", column).ax for f in (frame.drop_nulls(), frame)
    )
    (note,) = [t for t in short.texts if "not shown" in t.get_text()]
    assert _inside(short, note)
    full.figure.canvas.draw()
    assert short.get_window_extent().width >= 0.98 * full.get_window_extent().width


def test_a_long_column_name_is_not_broken_inside_a_word() -> None:
    column = "pct_counts_mitochondrial_genes_per_cell"
    frame = pl.DataFrame(
        {"dim_1": [0.0, 1.0, 2.0], "dim_2": [0.0, 1.0, 0.0], column: [1.0, 2.0, 3.0]}
    )
    ax = embedding_plot(frame, "umap", column).ax
    shown = ax.child_axes[0].get_title(loc="left")
    assert shown.split() == ["Pct", *column.split("_")[1:]]  # words, none broken
    assert _inside(ax, ax.child_axes[0])


def test_paga_has_the_order_and_colours_of_the_map(sc, monkeypatch) -> None:
    paga = bv.traj.run_paga(sc, "sample", verbose=0)
    assert paga is not None
    # s1 to s11: the order of text is not the order of numbers
    names = [f"s{i}" for i in range(1, 12)]
    cells = pl.DataFrame(
        {
            "dim_1": [float(i % 11) for i in range(110)],
            "dim_2": [float(i // 11) for i in range(110)],
            "sample": names * 10,
        }
    )
    nodes = cells.group_by("sample").agg(
        pl.col("dim_1", "dim_2").median(), n_cells=pl.len()
    )
    nodes = nodes.rename({"sample": "cluster"}).sort("cluster")  # as bixverse does
    edges = pl.DataFrame(
        schema={c: pl.Float64 for c in ("x", "y", "xend", "yend", "weight")}
    )
    graph = SimpleNamespace(nodes=nodes, edges=edges)
    monkeypatch.setattr(bv.pl, "extract_paga_plot_data", lambda *a, **k: graph)
    monkeypatch.setattr(bv.pl, "extract_embedding_data", lambda *a, **k: cells)

    def key(ax: Axes) -> list[tuple[str, str]]:
        legend = ax.get_legend()
        assert legend is not None
        return [
            (t.get_text(), to_hex(p.get_facecolor()))
            for p, t in zip(legend.get_patches(), legend.get_texts(), strict=False)
        ]

    over = embedding_plot(cells, "umap", "sample").ax
    assert key(paga_plot(sc, paga).ax) == key(over)


@pytest.mark.parametrize(
    "genes, mode, label",
    [
        (["a"], "free", "98"),
        (["a", "b"], "shared", "96"),
        (["flat"], "free", "2"),
        (["a", "b"], "free", "1"),
        (["adt"], "free", "120"),
    ],
)
def test_the_top_of_the_colour_bar_says_what_yellow_means(genes, mode, label) -> None:
    frame = _frame(
        a=[float(v) for v in range(1, 101)],
        b=[1.0] * 100,
        flat=[2.0] * 100,
        adt=[120.0] * 100,
    ).filter(pl.col("gene").is_in(genes))
    bar = feature_plot(frame, genes, scale_mode=mode).ax[-1].child_axes[0]
    bar.figure.canvas.draw()
    assert bar.get_yticklabels()[-1].get_text() == label


@pytest.mark.parametrize("genes, mode", [(["a"], "free"), (["a", "b"], "shared")])
def test_one_gene_or_one_scale_keeps_the_short_line(genes, mode) -> None:
    frame = _frame(a=[2.0] * 100, b=[1.0] * 100).filter(pl.col("gene").is_in(genes))
    assert "100% of cells" in _strings(
        feature_plot(frame, genes, scale_mode=mode).ax[0]
    )


def test_the_line_of_a_narrow_map_stays_clear_of_its_title_and_the_next() -> None:
    frame = _frame(a=[0.0] * 50 + [3.0] * 50, b=[2.0] * 100)
    frame = frame.with_columns(dim_1=pl.col("dim_1") * 0.1)
    ax, beside = feature_plot(frame, ["a", "b"]).ax
    ax.figure.canvas.draw()
    (line,) = [t for t in ax.texts if "of cells" in t.get_text()]
    (title,) = [t for t in ax.texts if t.get_text() == "a"]
    assert line.get_window_extent().x1 < beside.texts[0].get_window_extent().x0
    assert not line.get_window_extent().overlaps(title.get_window_extent())


def _split(**genes: list[float]) -> pl.DataFrame:
    """Half the cells ctrl, half stim, and ten with no condition."""
    frame = _frame(**{g: [*v, *[99.0] * 10] for g, v in genes.items()})
    n = frame.height // len(genes)
    half = (n - 10) // 2
    condition = ["ctrl"] * half + ["stim"] * half + [None] * 10
    return frame.with_columns(condition=pl.Series(condition * len(genes)))


def test_split_gene_maps_have_a_row_per_gene_and_a_column_per_level() -> None:
    frame = _split(a=[0.0] * 40 + [2.0] * 10 + [8.0] * 50, b=[1.0] * 100)
    axes = feature_plot(frame, ["a", "b"], split_by="condition").ax
    spots = [ax.get_subplotspec() for ax in axes]
    assert [(s.rowspan.start, s.colspan.start) for s in spots] == [
        (0, 0), (0, 1), (1, 0), (1, 1),
    ]  # fmt: skip
    assert {"a", "ctrl", "20% of cells"} <= set(_strings(axes[0]))
    assert {"a", "stim", "100% of cells"} <= set(_strings(axes[1]))
    # one scale and one view per row; cells without a level are not there
    assert [_points(ax)[-1].get_clim() for ax in axes] == [(0, 8)] * 2 + [(0, 1)] * 2
    assert len({(ax.get_xlim(), ax.get_ylim()) for ax in axes}) == 1
    assert [len(np.asarray(_points(ax)[0].get_offsets())) for ax in axes] == [50] * 4
    # the point size of the whole map, not of a panel
    whole = _points(feature_plot(frame.drop_nulls(), ["a"]).ax[0])[0]
    assert _points(axes[0])[0].get_sizes()[0] == whole.get_sizes()[0]


def _bars(axes) -> list[tuple[str, list[str]]]:
    axes[0].figure.canvas.draw()
    return [
        (bar.get_title(loc="left"), [t.get_text() for t in bar.get_yticklabels()])
        for ax in axes
        for bar in ax.child_axes
    ]


def test_split_gene_maps_have_one_bar_a_row() -> None:
    frame = _split(a=[float(v) for v in range(1, 101)], b=[2.0] * 100)
    axes = feature_plot(frame, ["a", "b"], split_by="condition").ax
    assert _bars(axes) == [("Expression", ["0", "98"]), ("", ["0", "2"])]


def test_split_gene_maps_with_one_scale_have_one_bar() -> None:
    frame = _split(a=[8.0] * 100, b=[2.0] * 100)
    axes = feature_plot(frame, ["a", "b"], split_by="condition", scale_mode="shared").ax
    assert _bars(axes) == [("Expression", ["0", "8"])]
    assert {_points(ax)[-1].get_clim() for ax in axes} == {(0, 8)}


def test_split_gene_maps_need_the_column() -> None:
    with pytest.raises(ValueError, match="batch"):
        feature_plot(_frame(a=[1.0] * 20), ["a"], split_by="batch").ax


def test_split_gene_maps_read_the_column_from_the_object(sc) -> None:
    axes = feature_plot(sc, ["g0"], "pca", split_by="condition").ax
    assert [{"ctrl", "stim"} & set(_strings(ax)) for ax in axes] == [
        {"ctrl"},
        {"stim"},
    ]


def test_one_gene_does_not_need_a_list(sc) -> None:
    sc.cache.embeddings["umap"] = np.random.default_rng(0).normal(size=(sc.n_cells, 2))
    assert len(feature_plot(sc, "g0").ax) == 1
    with pytest.raises(ValueError, match="use `feature_plot`"):
        embedding_plot(sc, "umap", "g0").ax


def _hexagons(ax: Axes) -> list[PolyCollection]:
    return [c for c in ax.collections if type(c) is PolyCollection]


def _heap(types: list[str], **columns: list[float]) -> pl.DataFrame:
    """Ten cells on one spot and one cell far from it."""
    assert len(types) == 11
    place = {"dim_1": [0.0] * 10 + [9.0], "dim_2": [0.0] * 10 + [9.0]}
    return pl.DataFrame({**place, "kind": types, **columns})


def test_a_hexagon_has_the_colour_of_its_most_common_type() -> None:
    cells = _heap(["b"] * 4 + ["a"] * 6 + ["b"])
    colours = {"a": "#ff0000", "b": "#0000ff"}
    ax = embedding_plot(cells, "umap", "kind", geom="hex", colours=colours).ax
    (hexagons,) = _hexagons(ax)
    faces = dict(
        zip(
            np.asarray(hexagons.get_offsets())[:, 0].round().tolist(),
            [to_hex(tuple(c)) for c in np.asarray(hexagons.get_facecolor())],
            strict=True,
        )
    )
    assert faces == {0.0: "#ff0000", 9.0: "#0000ff"}
    assert not _points(ax)
    said = " ".join(" ".join(_strings(ax)).split())
    assert "11 cells in 2 hexagons" in said
    legend = ax.get_legend()
    assert legend is not None  # still the cells, not the hexagons
    assert [t.get_text() for t in legend.get_texts()] == ["a (6)", "b (5)"]


def test_hexagons_are_regular_and_as_many_across_as_asked() -> None:
    ax = embedding_plot(_heap(["a"] * 11), "umap", "kind", geom="hex", bins=20).ax
    (hexagons,) = _hexagons(ax)
    corners = np.asarray(hexagons.get_paths()[0].vertices)[:-1]
    sides = np.hypot(*(corners - np.roll(corners, 1, axis=0)).T)
    assert np.allclose(sides[sides > 1e-9], sides.max(), rtol=0.01)
    left, right = ax.get_xlim()
    assert np.ptp(corners[:, 0]) == pytest.approx((right - left) / 20)
    with pytest.raises(ValueError, match="bins"):
        embedding_plot(_heap(["a"] * 11), "umap", "kind", geom="hex", bins=0).ax


def test_a_hexagon_of_a_number_is_the_mean() -> None:
    cells = _heap(["a"] * 11, depth=[1.0] * 5 + [3.0] * 5 + [7.0])
    ax = embedding_plot(cells, "umap", "depth", geom="hex").ax
    (hexagons,) = _hexagons(ax)
    assert sorted(np.asarray(hexagons.get_array())) == [2.0, 7.0]
    assert "Mean depth" in " ".join(ax.child_axes[0].get_title(loc="left").split())


def test_a_gene_in_hexagons_is_the_mean_and_nought_is_grey() -> None:
    cells = _heap(["a"] * 11, expression=[0.0] * 5 + [4.0] * 5 + [0.0])
    axes = feature_plot(cells.with_columns(gene=pl.lit("g")), "g", geom="hex").ax
    (hexagons,) = _hexagons(axes[0])
    assert sorted(np.asarray(hexagons.get_array())) == [0.0, 2.0]
    axes[0].figure.canvas.draw()
    faces = {to_hex(tuple(c)) for c in np.asarray(hexagons.get_facecolor())}
    assert to_hex(PALE) in faces
    assert any(t.startswith("45% of cells") for t in _strings(axes[0]))
    assert _bars(axes) == [("Mean\nexpression", ["0", "2"])]


def test_a_hexagon_with_a_trace_of_a_gene_is_grey_and_so_is_the_foot_of_the_bar() -> (
    None
):
    cells = _heap(["a"] * 11, expression=[0.4] + [0.0] * 9 + [4.0])
    axes = feature_plot(cells.with_columns(gene=pl.lit("g")), "g", geom="hex").ax
    (hexagons,) = _hexagons(axes[0])
    trace, much = sorted(np.asarray(hexagons.get_array()))
    nought, faint, full = (
        to_hex(tuple(c)) for c in hexagons.to_rgba(np.array([0.0, trace, much]))
    )
    assert 0 < trace < 0.05 * much
    assert nought == faint == to_hex(PALE) != full


def test_split_gene_maps_in_hexagons_share_the_row_scale() -> None:
    axes = feature_plot(_split(a=[1.0] * 100), "a", split_by="condition", geom="hex").ax
    limits = {h.get_clim() for ax in axes for h in _hexagons(ax)}
    assert len(limits) == 1


@pytest.mark.parametrize(("geom", "raster"), [("raster", True), ("points", False)])
def test_points_are_a_picture_or_shapes(geom, raster) -> None:
    cells = _heap(["a"] * 11, expression=[1.0] * 11).with_columns(gene=pl.lit("g"))
    for ax in (
        embedding_plot(cells, "umap", "kind", geom=geom).ax,
        feature_plot(cells, "g", geom=geom).ax[0],
    ):
        assert _points(ax) and all(p.get_rasterized() is raster for p in _points(ax))


def test_the_colour_bar_of_a_split_map_has_plain_numbers() -> None:
    frame = _frame(a=[120.0] * 100).with_columns(s=pl.Series(["x", "y"] * 50))
    bar = feature_plot(frame, "a", split_by="s").ax[-1].child_axes[0]
    bar.figure.canvas.draw()
    assert bar.get_yticklabels()[-1].get_text() == "120"


@pytest.mark.parametrize("kinds, entries", [(300, None), (12, 12)])
def test_many_whole_numbers_get_a_colour_scale(kinds, entries) -> None:
    frame = _frame(a=[1.0] * 300).with_columns(n=pl.Series(np.arange(300) % kinds))
    ax = embedding_plot(frame, "umap", "n").ax
    legend = ax.get_legend()
    assert (legend and len(legend.get_texts())) == entries
    assert bool(ax.child_axes) == (entries is None)


def test_many_clusters_keep_the_colours_given_and_a_null_is_no_value() -> None:
    frame = _frame(a=[1.0] * 480).with_columns(n=pl.Series(np.arange(480) % 120))
    colours = {str(i): "#123456" for i in range(120)}
    assert embedding_plot(frame, "umap", "n", colours=colours).ax.get_legend()
    hundred = frame.with_columns(n=pl.when(pl.col("n") < 100).then("n"))
    assert embedding_plot(hundred, "umap", "n").ax.get_legend()


def test_a_map_of_any_number_says_what_it_is() -> None:
    cells = pl.DataFrame(
        {
            "dim_1": [float(i % 10) for i in range(100)],
            "dim_2": [float(i // 10) for i in range(100)],
            "side": ["l", "r"] * 50,
            "comp_01": [1e-10, 2.0] * 50,  # the solver writes 1e-10 for nought
            "age": [3.0] * 100,
        }
    )
    first, second = feature_plot(cells, ["comp_01", "age"], value="score").ax
    assert "Programme 1" in _strings(first) and "age" in _strings(second)
    assert not any("of cells" in t for t in _strings(first))
    assert {t.get_fontstyle() for t in first.texts} == {"normal"}
    assert len(np.asarray(_points(first)[-1].get_offsets())) == 50
    assert _bars([first, second]) == [("", ["0", "2"]), ("Score", ["0", "3"])]
    split = feature_plot(cells, "age", value="years", split_by="side", geom="hex").ax
    assert [name for name, _ in _bars(split)] == ["Mean\nyears"]
    assert not any("of cells" in t for ax in split for t in _strings(ax))
    with pytest.raises(ValueError, match="nope"):
        feature_plot(cells, "nope").ax


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_a_missing_number_is_no_nought(missing) -> None:
    cells = pl.DataFrame(
        {
            "dim_1": [0.0, 0.0, 9.0, 9.0],
            "dim_2": [0.0, 0.0, 9.0, 9.0],
            "a": [10.0, missing, 100.0, 100.0],
            "b": [1.0, 1.0, 1.0, 1.0],
            "none": pl.Series([missing] * 4, dtype=pl.Float64),
        }
    )
    hexed = feature_plot(cells, "a", value="age", geom="hex", bins=3).ax[0]
    values = next(c for c in hexed.collections if c.get_array() is not None).get_array()
    assert sorted(np.asarray(values)) == [10, 100]
    axes = feature_plot(cells, ["a", "b", "none"], value="age", scale_mode="shared").ax
    assert {_points(ax)[-1].get_clim() for ax in axes[:2]} == {(0.0, 100.0)}


def test_a_table_may_have_columns_called_gene_and_expression() -> None:
    cells = pl.DataFrame({"dim_1": [0.0, 1.0], "dim_2": [0.0, 1.0], "a": [1.0, 2.0]})
    for name in ("gene", "expression"):
        extra = cells.with_columns(pl.Series(name, [1.0, 2.0]))
        assert feature_plot(extra, "a", value="age").ax[0].collections
    assert feature_plot(extra, "expression", value="age").ax[0].collections


def test_numbers_below_nought_are_sent_to_the_plot_that_draws_them() -> None:
    cells = pl.DataFrame({"dim_1": [0.0, 1.0], "dim_2": [0.0, 1.0], "a": [-1.0, 2.0]})
    with pytest.raises(ValueError, match="embedding_plot"):
        feature_plot(cells, "a", value="score").ax


def test_paga_leaves_the_names_to_the_legend(sc) -> None:
    paga = bv.traj.run_paga(sc, "cell_type", verbose=0)
    assert paga is not None
    ax = paga_plot(sc, paga, embedding="pca", lineages=LINEAGES).ax
    assert not {"T", "B", "Mono"} & set(_strings(ax))


def test_a_shared_scale_fits_the_hexagons_that_are_drawn() -> None:
    rng = np.random.default_rng(0)
    cells = pl.DataFrame(rng.normal(size=(3000, 2)), schema=["dim_1", "dim_2"])
    cells = cells.with_columns(a=rng.exponential(1, 3000), b=rng.exponential(3, 3000))
    plot = feature_plot(cells, ["a", "b"], geom="hex", scale_mode="shared")
    maps = [c for ax in plot.size(2, 1.4).ax for c in ax.collections]
    maps = [c for c in maps if c.get_array() is not None]
    means = np.concatenate([np.asarray(c.get_array()) for c in maps])
    assert maps[0].norm.vmax == pytest.approx(np.quantile(means[means > 0], 0.98))


def test_a_small_map_leaves_a_larger_corner_for_its_arrows() -> None:
    xy = np.random.default_rng(0).uniform(0, 10, (3000, 2))
    cells = pl.concat(
        pl.DataFrame(
            {"dim_1": xy[:, 0], "dim_2": xy[:, 1], "gene": g, "expression": 1.0}
        )
        for g in "abc"
    )
    plot = feature_plot(cells, list("abc"))
    free = []  # the share of the map left of and under the cells
    for drawn in (plot, plot.size("column")):
        ax = drawn.ax[0]
        sides = zip((ax.get_xlim(), ax.get_ylim()), xy.min(axis=0), strict=True)
        free.append(max((at - low) / (high - low) for (low, high), at in sides))
    assert free[1] > free[0] + 0.05


@pytest.mark.parametrize("gap", [None, float("nan")])
def test_a_cell_with_no_place_is_named(gap) -> None:
    frame = pl.DataFrame({"dim_1": [0.0, gap], "dim_2": [0.0, 1.0], "kind": ["a", "b"]})
    with pytest.raises(ValueError, match="no place"):
        embedding_plot(frame, "umap", "kind").ax


def test_a_score_can_run_pale_to_dark_with_nought_still_grey() -> None:
    axes = feature_plot(_frame(g=[0.0, 1.0, 4.0]), "g", cmap="magma_r").ax
    nought, has = _points(axes[0])
    # darker than on the other scales: this one starts pale
    assert {to_hex(c) for c in np.asarray(nought.get_facecolor())} == {"#bfc4c8"}
    assert has.get_cmap().name == "magma_r"
