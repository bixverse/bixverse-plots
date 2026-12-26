from typing import cast

import bixverse as bv
import bixverse.metacells
import bixverse.params
import numpy as np
import polars as pl
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.legend import Legend
from matplotlib.text import Text

from bixverse_plots import panel
from bixverse_plots.look import PALE
from bixverse_plots.pl import (
    dot_plot,
    embedding_plot,
    heatmap_plot,
    metacell_embedding_plot,
)

pytestmark = pytest.mark.usefixtures("nature")


@pytest.fixture(scope="module")
def mc(sc) -> bv.MetaCells:
    params = bv.params.SeacellsParams(n_sea_cells=12)
    made = bv.metacells.generate_seacells(sc, params, regenerate_knn=True, verbose=0)
    bv.metacells.calc_meta_cell_purity(made, sc.obs()["cell_type"].to_list())
    return made


def _scatters(ax) -> list[PathCollection]:
    return [c for c in ax.collections if isinstance(c, PathCollection)]


def test_a_metacell_stands_on_a_cell_of_its_own_with_its_size_and_colour(
    sc, mc
) -> None:
    shades = {"T": "#112233", "B": "#445566", "Mono": "#778899"}
    ax = metacell_embedding_plot(sc, mc, "cell_type", "pca", colours=shades).ax
    cells, circles = _scatters(ax)
    assert len(np.asarray(cells.get_offsets())) == sc.obs(filtered=True).height
    places = bv.pl.extract_embedding_data(
        sc, "pca", obs_cols=["cell_idx", "cell_type"]
    ).join(mc.cell_assignments(), on="cell_idx")
    offsets = np.ma.getdata(circles.get_offsets())
    faces = [to_hex(tuple(c)) for c in np.asarray(circles.get_facecolor())]
    areas = circles.get_sizes()
    assert len(offsets) == mc.n_cells
    of_area = []
    for (x, y), face in zip(offsets, faces, strict=True):
        here = places.filter(
            (pl.col("dim_1") - x).abs() < 1e-6, (pl.col("dim_2") - y).abs() < 1e-6
        )
        own = places.filter(meta_cell_idx=here["meta_cell_idx"][0])
        assert face == shades[own["cell_type"].mode().sort()[0]]
        of_area.append(own.height)
    assert areas / areas.max() == pytest.approx(np.array(of_area) / max(of_area))


def test_a_number_of_the_metacells_has_a_scale(sc, mc) -> None:
    ax = metacell_embedding_plot(sc, mc, "mc_purity", "pca").ax
    drawn = np.sort(np.asarray(_scatters(ax)[1].get_array()))
    assert drawn == pytest.approx(np.sort(mc.obs()["mc_purity"].to_numpy()))
    with pytest.raises(ValueError, match="nothere"):
        metacell_embedding_plot(sc, mc, "nothere", "pca").ax


def test_key_titles_are_in_sentence_case(sc, mc) -> None:
    ax = metacell_embedding_plot(sc, mc, "mc_purity", "pca").ax
    assert ax.child_axes[0].get_title(loc="left") == "Purity"
    assert ax.get_legend().get_title().get_text() == "Cells per metacell"


def _drawn(ax):
    ax.figure.canvas.draw()
    return cast("FigureCanvasAgg", ax.figure.canvas).get_renderer()


@pytest.mark.parametrize("n", [20, 24])
def test_many_levels_take_a_second_column_clear_of_the_size_key(sc, mc, n) -> None:
    column = f"kinds{n}"
    cells = sc.obs()["cell_type"].len()
    sc.add_obs(pl.DataFrame({column: [f"kind {i % n}" for i in range(cells)]}))
    ax = metacell_embedding_plot(sc, mc, column, "pca").ax
    renderer = _drawn(ax)
    sizes = next(c for c in ax.get_children() if isinstance(c, Legend))
    levels = ax.get_legend()
    assert levels is not sizes
    assert levels.get_title().get_text() in ("", "None")
    one, two = (k.get_window_extent(renderer) for k in (levels, sizes))
    assert not one.overlaps(two)
    page = ax.figure.bbox
    assert page.x0 <= one.x0 and one.x1 <= page.x1 and page.y0 <= one.y0
    assert len({round(t.get_window_extent(renderer).x0) for t in levels.texts}) == 2


def test_a_long_name_is_not_broken_in_the_title_of_the_bar(sc, mc) -> None:
    name = "pct_counts_mitochondrial_genes_per_cell"
    mc.add_obs(pl.DataFrame({name: np.linspace(0, 1, mc.n_cells)}))
    ax = metacell_embedding_plot(sc, mc, name, "pca").ax
    renderer = _drawn(ax)
    bar = ax.child_axes[0]
    shown = bar.get_title(loc="left")
    assert shown.split() == ["Pct", *name.split("_")[1:]]  # words, none broken
    title = next(
        t for t in bar.findobj(Text) if t.get_text() == shown
    ).get_window_extent(renderer)
    assert title.x1 <= ax.figure.bbox.x1


def test_a_gene_colours_the_metacells_with_its_name_in_italic(sc, mc) -> None:
    ax = metacell_embedding_plot(sc, mc, "g0", "pca").ax
    drawn = np.sort(np.asarray(_scatters(ax)[1].get_array()))
    held = bv.pl.extract_gene_expression(mc, ["g0"])["g0"].to_numpy()
    assert drawn == pytest.approx(np.sort(held))
    title = next(t for t in ax.child_axes[0].findobj(Text) if t.get_text() == "g0")
    assert title.get_fontstyle() == "italic"
    named = metacell_embedding_plot(
        sc, mc, "g0", "pca", feature_labels={"g0": "CD3E"}
    ).ax
    assert named.child_axes[0].get_title(loc="left") == "CD3E"
    with pytest.raises(ValueError, match="or gene"):
        metacell_embedding_plot(sc, mc, "nothere", "pca").ax


def _entries(ax) -> list[str]:
    return [t.get_text() for k in ax.findobj(Legend) for t in k.texts]


def test_kept_adds_the_share_of_a_type_in_a_metacell_of_that_type(sc, mc) -> None:
    of = mc.cell_assignments().join(
        sc.obs(filtered=True).select("cell_idx", "cell_type"), on="cell_idx"
    )
    top = of.group_by("meta_cell_idx").agg(
        top=pl.col("cell_type").mode().sort().first()
    )
    of = of.join(top, on="meta_cell_idx")
    n = dict(top["top"].cast(pl.String).value_counts().iter_rows())
    drawn = metacell_embedding_plot(sc, mc, "cell_type", "pca", kept=True)
    expected = []
    for kind in sorted(of["cell_type"].cast(pl.String).unique()):
        own = of.filter(pl.col("cell_type").cast(pl.String) == kind)
        share = (own["top"].cast(pl.String) == kind).mean()
        expected.append(f"{kind} ({n.get(kind, 0)}, {100 * share:.0f}%)")
    ax = drawn.ax
    assert [t for t in _entries(ax) if "(" in t] == expected
    key = ax.get_legend()
    assert key.get_title().get_text() == "Metacells, % of cells kept"
    box = key.get_window_extent(_drawn(ax))
    assert box.x1 <= ax.figure.bbox.x1
    plain = metacell_embedding_plot(sc, mc, "cell_type", "pca").ax
    assert not any("%" in t for t in _entries(plain))


def test_kept_type_without_a_metacell_of_its_own_has_none(sc, mc) -> None:
    cells = sc.obs()["cell_type"].len()
    sc.add_obs(pl.DataFrame({"rarity": ["rare"] + ["common"] * (cells - 1)}))
    ax = metacell_embedding_plot(sc, mc, "rarity", "pca", kept=True).ax
    assert "rare (0, 0%)" in _entries(ax)


@pytest.mark.parametrize("colour_by", ["mc_purity", "g0"])
def test_kept_wants_a_column_of_the_cells(sc, mc, colour_by) -> None:
    with pytest.raises(ValueError, match="kept"):
        metacell_embedding_plot(sc, mc, colour_by, "pca", kept=True).ax


def test_a_metacell_of_unlabelled_cells_is_pale(sc, mc) -> None:
    lost = mc.cell_assignments().filter(meta_cell_idx=0)["cell_idx"].to_list()
    held = sc.obs().select(
        holey=pl.when(~pl.col("cell_idx").is_in(lost)).then("cell_type")
    )
    sc.add_obs(held)
    circles = _scatters(metacell_embedding_plot(sc, mc, "holey", "pca").ax)[1]
    faces = [to_hex(tuple(c)) for c in np.asarray(circles.get_facecolor())]
    assert len(faces) == mc.n_cells
    assert faces.count(to_hex(PALE)) == 1


@pytest.mark.parametrize("kind", [float, int])
def test_a_number_of_the_cells_is_refused(sc, mc, kind) -> None:
    cells = sc.obs().height
    sc.add_obs(pl.DataFrame({f"n_{kind.__name__}": np.arange(cells, dtype=kind)}))
    with pytest.raises(ValueError, match="A number of the cells"):
        metacell_embedding_plot(sc, mc, f"n_{kind.__name__}", "pca").ax


def test_a_boolean_column_of_the_cells_colours_the_metacells(sc, mc) -> None:
    sc.add_obs(pl.DataFrame({"flag": np.arange(sc.obs().height) % 2 == 0}))
    ax = metacell_embedding_plot(sc, mc, "flag", "pca").ax
    assert "true" in " ".join(_entries(ax))


def test_a_text_column_of_the_metacells_is_not_called_missing(sc, mc) -> None:
    mc.add_obs(pl.DataFrame({"note": ["a"] * mc.n_cells}))
    with pytest.raises(ValueError, match="Not a number of the metacells"):
        metacell_embedding_plot(sc, mc, "note", "pca").ax


def test_metacells_are_not_called_cells(sc, mc) -> None:
    mc.add_obs(pl.DataFrame({"parity": ["a", "b"] * (mc.n_cells // 2)}))
    legend = dot_plot(mc, ["g0", "g20"], "parity").ax.get_legend()
    assert legend is not None
    assert legend.get_title().get_text() == "% of metacells"
    heat = heatmap_plot(mc, ["g0"], "parity", max_cells_per_group=2).figure
    said = {t.get_text() for t in heat.findobj(Text)}
    assert any(s.startswith("2 random metacells per group") for s in said)


def test_a_narrow_figure_keeps_both_legends_of_long_types_inside(sc, mc) -> None:
    kinds = sc.obs(filtered=True)["cell_type"].to_list()
    long = [f"a very long name of the {k} cell type" for k in kinds]
    sc.add_obs(pl.DataFrame({"long_type": long}))
    plot = metacell_embedding_plot(sc, mc, "long_type", "pca", kept=True)
    ax = plot.size("column").ax
    FigureCanvasAgg(ax.figure).draw()
    (sizes,) = [c for c in ax.get_children() if isinstance(c, Legend)]
    (types,) = ax.figure.legends  # too wide beside the map, so under it
    for legend in (sizes, types):
        box = legend.get_window_extent()
        assert box.x0 >= 0 and box.x1 <= ax.figure.bbox.x1
    assert types.get_window_extent().y1 <= ax.get_window_extent().y0


def test_the_bar_of_pure_metacells_does_not_go_past_1(sc, mc) -> None:
    pure = mc.obs().with_columns(mc_purity=pl.lit(1.0))
    mc.obs = lambda *a, **k: pure
    try:
        ax = metacell_embedding_plot(sc, mc, "mc_purity", "pca").ax
        points = _scatters(ax)[-1]
        assert points.get_clim() == (0, 1)
    finally:
        del mc.obs


def test_moving_the_legend_keeps_the_key_to_the_sizes(sc, mc) -> None:
    plot = metacell_embedding_plot(sc, mc, "cell_type", "pca")
    ax = plot.legend(loc="lower left").legend(loc="upper center", ncols=2).ax
    keys = [k for k in ax.get_children() if isinstance(k, Legend)]
    titles = [k.get_title().get_text() for k in keys]
    assert titles == ["Cells per metacell", ""]  # the types have no heading
    assert keys[1]._ncols == 2


def test_a_panel_writes_the_types_of_two_maps_once(sc, mc) -> None:
    plot = metacell_embedding_plot(sc, mc, "cell_type", "pca")
    said = [
        [k.get_title().get_text() for k in ax.get_children() if isinstance(k, Legend)]
        for ax in panel(plot, plot).ax
    ]
    assert said == [["Cells per metacell"], ["Cells per metacell", ""]]
    # one legend for both: a type has one colour, whatever its mark
    both = panel(embedding_plot(sc, "pca", "cell_type"), plot, legend="right")
    assert len(both.figure.findobj(Legend)) == 2  # the types and the key to sizes
