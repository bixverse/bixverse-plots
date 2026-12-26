from dataclasses import replace

import bixverse as bv
import bixverse.params
import numpy as np
import polars as pl
import pytest
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text

from bixverse_plots.look import INK
from bixverse_plots.pl import (
    gene_trend_heatmap_plot,
    gene_trend_plot,
    trajectory_plot,
)
from bixverse_plots.trajectories import _path, _trunk

pytestmark = pytest.mark.usefixtures("nature")
SHADES = {"A": "#112233", "B": "#aa5566"}


@pytest.fixture(scope="module")
def fate(sc) -> bv.traj.PalantirRes:
    """T and B as the two ends of a made-up run that starts in Mono."""
    obs = sc.obs(filtered=True).with_row_index()
    kind = obs["cell_type"].to_numpy()
    rng = np.random.default_rng(1)
    time = np.where(kind == "Mono", 0.0, 0.6) + 0.4 * rng.random(obs.height)
    a = np.where(kind == "T", 0.9, np.where(kind == "B", 0.0, 0.5))
    ids = obs["cell_id"]

    def last(k: str) -> str:
        return ids[int(np.argmax(np.where(kind == k, time, -1)))]

    return bv.traj.PalantirRes(
        pseudotime=pl.DataFrame({"cell_id": ids, "pseudotime": time, "entropy": 1 - a}),
        branch_probs=pl.DataFrame({"cell_id": ids, "A": a, "B": 1 - a}),
        terminal_states={"A": last("T"), "B": last("B")},
        waypoints=(),
        start_cell=ids[int(np.argmin(time))],
        multiscale=pl.DataFrame({"cell_id": ids}),
        run_info={},
    )


def _place(sc, cell: str) -> np.ndarray:
    frame = bv.pl.extract_embedding_data(sc, "pca", obs_cols=["cell_id"])
    return frame.filter(cell_id=cell).select("dim_1", "dim_2").to_numpy()[0]


def test_every_arrow_goes_from_the_start_cell_to_the_end_cell(sc, fate) -> None:
    ax = trajectory_plot(sc, fate, "pca", colours=SHADES).ax
    arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
    assert [to_hex(p.get_edgecolor()) for p in arrows] == list(SHADES.values())
    trunks = [np.asarray(line.get_xydata()) for line in ax.lines][1::2]
    ends = fate.terminal_states.values()
    for trunk, arrow, end in zip(trunks, arrows, ends, strict=True):
        assert trunk[0] == pytest.approx(_place(sc, fate.start_cell), abs=1e-4)
        path = ax.transData.transform(np.asarray(arrow.get_path().vertices))
        aim = ax.transData.transform(_place(sc, end))
        assert np.linalg.norm(path - aim, axis=1).min() < 4  # pixels
    cloud = next(c for c in ax.collections if isinstance(c, PathCollection))
    drawn = np.sort(np.asarray(cloud.get_array()))
    assert drawn == pytest.approx(np.sort(fate.pseudotime["pseudotime"].to_numpy()))


def test_an_arrow_stays_on_the_cells_and_jumps_a_gap_where_it_is_narrow() -> None:
    rng = np.random.default_rng(0)
    # a bent arm of cells, and an island beside its end
    turn = np.pi * rng.random(1500)
    arm = 10 * np.stack([np.cos(turn), np.sin(turn)], axis=1)
    cells = np.concatenate([arm, [[-10.0, -8.0]] + rng.normal(size=(300, 2)) * 0.8])
    cells[:1500] += rng.normal(size=(1500, 2)) * 0.5
    first, last = int(np.argmax(cells[:1500, 0])), 1500
    line = _path(cells, np.ones(1800), first, last)
    off = np.linalg.norm(line[:, None] - cells[None], axis=2).min(axis=1)
    on_arm = line[:, 1] > 0
    assert off[on_arm].max() < 0.5
    middle = np.linalg.norm(line[on_arm], axis=1)[5:]
    assert middle.min() > 8.5  # it does not cut the bend
    assert np.abs(line[~on_arm, 0] + 10).max() < 2.5


def test_named_cells_are_marked_where_they_are(sc, fate) -> None:
    ax = trajectory_plot(sc, fate, "pca", cells={"one": "c5"}).ax
    mark = next(t for t in ax.texts if t.get_text() == "one")
    assert mark.xy == pytest.approx(_place(sc, "c5"), abs=1e-4)
    with pytest.raises(ValueError, match="nowhere"):
        trajectory_plot(sc, fate, "pca", cells={"one": "nowhere"}).ax


def _trends() -> pl.DataFrame:
    """Three genes: on at the start, at the end of A (long) and of B (short)."""
    rows = []
    for branch, end in (("A", 1.0), ("B", 0.5)):
        for t in np.linspace(0, end, 51):
            rows += [
                (branch, "early", t, 1 - t),
                (branch, "a", t, t if branch == "A" else 0.0),
                (branch, "b", t, 2 * t if branch == "B" else 0.0),
            ]
    names = ["branch", "gene", "pseudotime", "expression"]
    return pl.DataFrame(rows, schema=names, orient="row")


def test_a_gene_stands_in_the_block_where_it_is_highest() -> None:
    plot = gene_trend_heatmap_plot(_trends(), ["b", "a", "early"], colours=SHADES)
    texts = [t.get_text() for ax in plot.figure.axes for t in ax.texts]
    assert [t for t in texts if t in ("early", "a", "b")] == ["early", "a", "b"]
    assert {"Start", "A", "B"} <= set(texts)
    # the long branch is twice as wide, at the same step of pseudotime
    tiles = [
        np.asarray(c.get_array()).shape
        for ax in plot.figure.axes
        for c in ax.collections
        if isinstance(c, QuadMesh) and c.get_clim() == (-3, 3)
    ]
    assert {s[1] for s in tiles if s[0] == 1} >= {101, 51}


def test_a_gene_asked_for_twice_has_one_row_in_the_heatmap() -> None:
    texts = gene_trend_heatmap_plot(_trends(), ["a", "a"]).figure.findobj(Text)
    assert [t.get_text() for t in texts].count("a") == 1


def test_trends_that_cannot_be_drawn_are_named() -> None:
    with pytest.raises(ValueError, match="gone"):
        gene_trend_heatmap_plot(_trends(), ["gone"]).ax
    lacking = _trends().filter((pl.col("branch") != "B") | (pl.col("gene") != "a"))
    with pytest.raises(ValueError, match="No fit in 'B'"):
        gene_trend_heatmap_plot(lacking).ax
    with pytest.raises(ValueError, match="n_genes"):
        gene_trend_heatmap_plot(_trends(), n_genes=0).ax


def _lab(colour: str) -> np.ndarray:
    """CIELAB of an sRGB colour under D65."""
    rgb = np.array(to_rgb(colour))
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    matrix = [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
              [0.0193, 0.1192, 0.9505]]  # fmt: skip
    xyz = matrix @ linear / [0.9505, 1.0, 1.089]
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def test_no_branch_looks_like_the_shared_trunk() -> None:
    trends = pl.DataFrame(
        [(n, "g", t, t) for n in "ABCDEF" for t in (0.0, 1.0)],
        schema=["branch", "gene", "pseudotime", "expression"],
        orient="row",
    )
    colours = {to_hex(line.get_color()) for line in gene_trend_plot(trends).ax[0].lines}
    assert len(colours) == 6
    for colour in colours:
        assert np.linalg.norm(_lab(colour) - _lab(INK)) > 20


def test_key_titles_are_in_sentence_case(sc, fate) -> None:
    for colour_by in ("pseudotime", "entropy"):
        ax = trajectory_plot(sc, fate, "pca", colour_by=colour_by).ax
        assert ax.child_axes[0].get_title(loc="left") == colour_by.capitalize()
        assert ax.get_legend().get_title().get_text() == "Branch"


@pytest.mark.parametrize(
    "ends",
    [
        {"A": 1.0, "B": 1.0},  # one gene in a block
        {"Erythroid": 1.0, "Megakaryocyte": 0.1},  # a tenth of the length
        {"Plasmacytoid dendritic": 1.0, "Classical monocyte": 0.5},  # long names
    ],
)
def test_block_names_stay_whole_and_apart(ends) -> None:
    rows = []
    for i, (branch, end) in enumerate(ends.items()):
        for t in np.linspace(0, end, 51):
            rows += [
                (branch, "early", t, 1 - t),
                (branch, "a", t, t / end if i == 0 else 0.0),
                (branch, "b", t, 2 * t / end if i == 1 else 0.0),
            ]
    frame = pl.DataFrame(
        rows, schema=["branch", "gene", "pseudotime", "expression"], orient="row"
    )
    figure = gene_trend_heatmap_plot(frame, ["early", "a", "b"]).figure
    figure.canvas.draw()
    wanted = ["Start", *ends]
    found = [
        (t.get_text(), t.get_window_extent())
        for ax in figure.axes
        for t in ax.texts
        if t.get_text() in wanted
    ]
    assert {n for n, _ in found} >= set(ends)
    for i, (name, box) in enumerate(found):
        assert box.x0 >= 0 and box.y0 >= 0, name
        assert box.x1 <= figure.bbox.x1 and box.y1 <= figure.bbox.y1, name
        for other, far in found[i + 1 :]:
            assert not box.overlaps(far), (name, other)


def test_arrows_are_named_on_the_map_only_when_asked(sc, fate) -> None:
    plain = trajectory_plot(sc, fate, "pca", colours=SHADES).ax
    assert not {t.get_text() for t in plain.texts} & set(SHADES)
    ax = trajectory_plot(sc, fate, "pca", colours=SHADES, labels=True).ax
    names = {t.get_text(): t for t in ax.texts if t.get_text() in SHADES}
    assert set(names) == set(SHADES)


def _selected(fate: bv.traj.PalantirRes) -> bv.traj.GeneTrendsRes:
    """Fits of nothing, on the cells more likely than not to end in a branch."""
    probs = fate.branch_probs
    return bv.traj.GeneTrendsRes(
        trends=pl.DataFrame(),
        branch_cells={
            b: tuple(probs.filter(pl.col(b) >= 0.5)["cell_id"]) for b in ("A", "B")
        },
        branches=("A", "B"),
        params={"use_magic": False},
        run_info={},
    )


def test_trend_panels_show_the_cells_of_each_branch_under_the_curve(sc, fate) -> None:
    grid = np.linspace(0, 1, 20)
    frame = pl.concat(
        pl.DataFrame({"branch": b, "gene": g, "pseudotime": grid, "expression": grid})
        for b in ("A", "B")
        for g in ("g0", "g20")
    )
    res = replace(_selected(fate), trends=frame, run_info={"n_cells": {}})
    axes = gene_trend_plot(res, x=sc, fate=fate, colours=SHADES).ax
    assert len(axes) == 4
    assert [a.get_title(loc="left") for a in axes] == ["A", "B", "", ""]
    assert [a.get_ylabel() for a in axes] == ["g0", "", "g20", ""]
    values = bv.pl.extract_gene_expression(sc, ["g0", "g20"])
    for i, gene in enumerate(("g0", "g20")):
        for j, branch in enumerate(("A", "B")):
            ax = axes[2 * i + j]
            (dots,) = ax.collections[:1]
            ids = list(res.branch_cells[branch])
            of = values.filter(pl.col("cell_id").is_in(ids))
            assert np.sort(np.asarray(dots.get_offsets())[:, 1]) == pytest.approx(
                np.sort(of[gene].to_numpy())
            )
            assert to_hex(dots.get_facecolor()[0]) == SHADES[branch]
            assert to_hex(ax.lines[-1].get_color()) == INK
        # one scale along a row, with every cell on it
        low, high = axes[2 * i].get_ylim()
        assert axes[2 * i + 1].get_ylim() == (low, high)
        assert high >= values[gene].max()


def test_cells_behind_trends_need_both_results_and_normalised_fits(sc, fate) -> None:
    res = replace(_selected(fate), trends=_trends(), run_info={"n_cells": {}})
    with pytest.raises(ValueError, match="both"):
        gene_trend_plot(res, x=sc).ax
    with pytest.raises(ValueError, match="both"):
        gene_trend_plot(res, fate=fate).ax
    with pytest.raises(ValueError, match="run_gene_trends"):
        gene_trend_plot(_trends(), x=sc, fate=fate).ax
    imputed = replace(res, params={"use_magic": True})
    with pytest.raises(ValueError, match="imputed"):
        gene_trend_plot(imputed, x=sc, fate=fate).ax
    mixed = replace(
        res, trends=_trends().with_columns(pl.col("gene").replace("a", "g0"))
    )
    with pytest.raises(ValueError, match="early"):
        gene_trend_plot(mixed, ["g0", "early"], x=sc, fate=fate).ax


def test_the_entropy_colours_end_where_all_branches_are_equally_likely(
    sc, fate
) -> None:
    ax = trajectory_plot(sc, fate, "pca", "entropy", colours=SHADES).ax
    (bar,) = ax.child_axes
    top = np.log(2)
    assert bar.get_ylim() == pytest.approx((0, top))
    assert bar.get_yticklabels()[-1].get_text() == "0.69"
    assert bar.get_yticks()[-1] == pytest.approx(top)
    assert all(t <= 0.88 * top for t in bar.get_yticks()[:-1])


def test_one_branch_keeps_the_entropy_scale_of_its_cells(sc, fate) -> None:
    one = replace(
        fate,
        branch_probs=fate.branch_probs.drop("B"),
        terminal_states={"A": fate.terminal_states["A"]},
    )
    ax = trajectory_plot(sc, one, "pca", "entropy").ax
    values = fate.pseudotime["entropy"]
    assert ax.child_axes[0].get_ylim() == pytest.approx((values.min(), values.max()))


def test_the_heatmap_can_say_the_highest_fit_of_every_gene() -> None:
    times = pl.col("gene").replace_strict({"early": 1, "a": 2, "b": 3})
    frame = _trends().with_columns(pl.col("expression") * times)

    def texts(**kwargs) -> list[str]:
        plot = gene_trend_heatmap_plot(
            frame, ["b", "a", "early"], colours=SHADES, **kwargs
        )
        # the heading is not in `ax.texts`
        return [t.get_text() for t in plot.figure.findobj(Text)]

    assert "Peak" not in texts()
    # in the order of the rows: early, a, b
    found = texts(show_level=True)
    assert "Peak" in found
    assert [t for t in found if t in ("1.0", "2.0", "3.0")] == ["1.0", "2.0", "3.0"]


def test_every_panel_with_cells_says_what_share_of_them_has_the_gene(sc, fate) -> None:
    grid = np.linspace(0, 1, 20)
    frame = pl.concat(
        pl.DataFrame(
            {"branch": b, "gene": "g0", "pseudotime": grid, "expression": grid}
        )
        for b in ("A", "B")
    )
    res = replace(_selected(fate), trends=frame, run_info={"n_cells": {}})
    values = bv.pl.extract_gene_expression(sc, ["g0"])
    axes = gene_trend_plot(res, x=sc, fate=fate, colours=SHADES).ax
    for ax, branch in zip(axes, "AB", strict=True):
        of = values.filter(pl.col("cell_id").is_in(list(res.branch_cells[branch])))
        share = f"{100 * (of['g0'].to_numpy() > 0).mean():.0f}% of cells"
        assert share in [t.get_text() for t in ax.texts]


def test_the_heatmap_key_says_clipped_only_where_a_value_is() -> None:
    def key(frame: pl.DataFrame) -> str:
        plot = gene_trend_heatmap_plot(frame, ["b", "a", "early"], colours=SHADES)
        said = [t.get_text() for t in plot.figure.findobj(Text)]
        return next(t for t in said if t.startswith("Z-score"))

    assert key(_trends()) == "Z-score"
    spike = pl.when(gene="a", pseudotime=1.0).then(100).otherwise(pl.col("expression"))
    assert key(_trends().with_columns(expression=spike)) == "Z-score\nclipped at ±3"


def test_a_trajectory_is_drawn_on_metacells(sc) -> None:
    params = bv.params.SeacellsParams(n_sea_cells=30)
    mc = bv.metacells.generate_seacells(sc, params, regenerate_knn=True, verbose=0)
    bv.pp.find_hvg(mc, hvg_no=60, verbose=0)
    bv.pp.calculate_pca(mc, 5, verbose=0)
    ids = mc.obs()["meta_cell_id"]
    time = np.linspace(0, 1, len(ids))
    fate = bv.traj.PalantirRes(
        pseudotime=pl.DataFrame({"cell_id": ids, "pseudotime": time, "entropy": time}),
        branch_probs=pl.DataFrame({"cell_id": ids, "A": time, "B": 1 - time}),
        terminal_states={"A": ids[-1], "B": ids[1]},
        waypoints=(),
        start_cell=ids[0],
        multiscale=pl.DataFrame({"cell_id": ids}),
        run_info={},
    )
    assert trajectory_plot(mc, fate, "pca").figure


def test_an_arrow_keeps_two_points_when_branches_part_at_the_end() -> None:
    a = np.stack([np.linspace(0, 1, 60), np.zeros(60)], 1)
    b = a.copy()
    a[-1, 1] = 0.5
    assert _trunk(a.copy(), [a, b], 0.02) == 58


def test_the_legend_of_many_branches_stays_clear_of_the_colour_bar(sc, fate) -> None:
    names = [f"branch {i:02d}" for i in range(15)]
    probs = fate.branch_probs.select(
        "cell_id", *(pl.lit(1 / 15).alias(n) for n in names)
    )
    many = replace(
        fate,
        branch_probs=probs,
        terminal_states={n: fate.terminal_states["A"] for n in names},
    )
    ax = trajectory_plot(sc, many, "pca").ax
    ax.figure.canvas.draw()
    bar = ax.child_axes[0].get_window_extent()
    assert not ax.get_legend().get_window_extent().overlaps(bar)


@pytest.mark.parametrize("plot", [gene_trend_plot, gene_trend_heatmap_plot])
def test_an_empty_list_of_genes_does_not_draw_them_all(plot) -> None:
    with pytest.raises(ValueError, match="empty"):
        plot(_trends(), []).ax


def test_the_key_names_only_the_arrows_that_are_drawn(sc, fate) -> None:
    def key(start: str, ends: dict[str, str]) -> list[str]:
        lost = replace(fate, start_cell=start, terminal_states=ends)
        legend = trajectory_plot(sc, lost, "pca").ax.get_legend()
        return [t.get_text() for t in legend.get_texts()] if legend else []

    assert key("gone", fate.terminal_states) == []
    ends = {**fate.terminal_states, "B": "gone"}
    assert key(fate.start_cell, ends) == ["Start", "A"]


def test_a_long_name_of_a_cell_is_not_put_in_a_circle(sc, fate) -> None:
    names = {"one": "c5", "a cell of interest": "c9"}
    ax = trajectory_plot(sc, fate, "pca", cells=names).ax
    ax.figure.canvas.draw()
    boxes = [
        t.get_bbox_patch().get_window_extent()
        for t in ax.texts
        if t.get_text() in names
    ]
    assert boxes[0].width == pytest.approx(boxes[0].height)
    assert boxes[1].width > 2 * boxes[1].height
