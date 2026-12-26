import base64
import gzip
import io
import re
import warnings
from collections.abc import Callable
from dataclasses import replace

import bixverse as bv
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.patches import Patch
from matplotlib.text import Text
from PIL import Image

import bixverse_plots as bp


@pytest.fixture
def obs() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "dim_1": np.r_[np.zeros(30), np.ones(20)] + np.linspace(0, 0.1, 50),
            "dim_2": np.linspace(0, 1, 50),
            "cell_type": ["T cell"] * 30 + ["B cell"] * 20,
            "sample": ["s1", "s2"] * 25,
        }
    )


def _scores(obs: pl.DataFrame) -> pl.DataFrame:
    """The cells of each type, a table with one bar per type."""
    return obs.group_by("cell_type").len().select(source="cell_type", es="len")


@pytest.fixture
def atoms(obs: pl.DataFrame) -> tuple[bp.Plot, bp.Plot, bp.Plot]:
    return (
        bp.pl.embedding_plot(obs, "umap", "cell_type"),
        bp.pl.bar_plot(_scores(obs)),
        bp.pl.composition_plot(obs, "cell_type", "sample"),
    )


def _where(plot: bp.Plot) -> dict[str, tuple[float, float]]:
    """Text to its left and top, as shares of the figure."""
    figure = plot.figure
    figure.canvas.draw()
    out = {}
    for text in figure.findobj(Text):
        box = text.get_window_extent()
        if text.get_text():
            out[text.get_text()] = (
                box.x0 / figure.bbox.width,
                box.y1 / figure.bbox.height,
            )
    return out


def test_an_atom_is_drawn_once_and_only_when_asked(obs: pl.DataFrame) -> None:
    atom = bp.pl.bar_plot(obs, term="nope")  # like ggplot: no error yet
    with pytest.raises(ValueError, match="nope"):
        _ = atom.ax
    with pytest.raises(TypeError, match="scor"):
        bp.pl.bar_plot(obs, scor="es")  # ty: ignore
    atom = bp.pl.bar_plot(_scores(obs))
    assert atom.ax is atom.ax
    assert isinstance(atom.figure, Figure)
    assert not plt.get_fignums()  # nothing is left open


def test_atoms_draw_on_your_own_axes(obs: pl.DataFrame) -> None:
    _, axes = plt.subplots(1, 2)
    atom = bp.pl.bar_plot(_scores(obs), ax=axes[1])
    assert axes[1].get_xlabel() == "Score"  # at once
    assert atom.ax is axes[1]
    assert not axes[0].has_data()


def test_side_by_side_and_on_top(atoms) -> None:
    a, b, c = atoms
    at = _where((a | b) / c)
    letters = [at[k] for k in "abc"]
    assert letters[0][0] < letters[1][0]
    assert letters[0][1] == pytest.approx(letters[1][1], abs=1e-3)
    assert letters[2][1] < letters[0][1]
    assert letters[2][0] == pytest.approx(letters[0][0], abs=1e-3)


def test_a_panel_is_as_large_as_its_largest_atom_in_every_place(atoms) -> None:
    a, b, _ = atoms
    alone = [p.figure.get_size_inches() for p in (a, b)]
    row = (a | b).figure.get_size_inches()
    assert row[0] == pytest.approx(2 * max(alone[0][0], alone[1][0]))
    assert (a | b).size(7.2, 3).figure.get_size_inches() == pytest.approx([7.2, 3])


def test_a_width_alone_lowers_maps_and_nothing_else(atoms) -> None:
    maps = bp.panel(_image, _image)
    width, height = maps.figure.get_size_inches()
    assert maps.size(width / 2).figure.get_size_inches() == pytest.approx(
        [width / 2, height / 2], rel=0.1
    )
    assert maps.size(2 * width).figure.get_figheight() == pytest.approx(height)
    mixed = bp.panel(_image, atoms[1])  # the bars keep their height
    assert mixed.size("column").figure.get_figheight() == pytest.approx(
        mixed.figure.get_figheight()
    )
    above = bp.panel(_image, atoms[1], ncol=1)
    narrow = above.size(above.figure.get_figwidth() / 2)
    image, bars = narrow.ax
    assert image.figure.bbox.height < 0.7 * bars.figure.bbox.height
    # a map is not lowered below the legend beside it
    legends = (atoms[0] | atoms[0]).size("column").figure
    legends.canvas.draw()
    for legend in legends.findobj(Legend):
        box = legend.get_window_extent()
        assert box.y0 >= 0 and box.y1 <= legends.bbox.y1


def test_the_places_are_equally_large(atoms) -> None:
    a, b, _ = atoms
    first, second = (a | b).ax
    assert first.figure.bbox.size == pytest.approx(second.figure.bbox.size)


def test_widths_share_out_the_figure(atoms) -> None:
    a, b, _ = atoms
    uneven = bp.panel(a, b, widths=[2, 1])
    first, second = uneven.ax
    assert first.figure.bbox.width == pytest.approx(
        2 * second.figure.bbox.width, abs=0.1 * uneven.figure.dpi
    )
    even = bp.panel(a, b, widths=[1, 1]).figure.get_figwidth()
    assert uneven.figure.get_figwidth() == pytest.approx(even)


def _image(ax: Axes) -> None:  # of a fixed shape, as a map is
    ax.imshow(np.eye(3))


def test_a_fixed_shape_gets_no_more_room_than_it_can_fill(atoms) -> None:
    wide = atoms[1].size(8, 2.5)
    mixed = bp.panel(_image, wide)
    image, bars = mixed.ax
    assert image.figure.bbox.width == pytest.approx(3.5 * image.figure.dpi, rel=0.03)
    assert bars.figure.bbox.width == pytest.approx(8 * bars.figure.dpi, rel=0.03)
    # given a size, the others take what it cannot fill
    image, bars = mixed.size(14, 2.5).ax
    assert image.figure.bbox.width == pytest.approx(3.5 * image.figure.dpi, rel=0.03)
    # two of a shape stay equally large, and `widths` are taken as they are
    first, second = bp.panel(_image, _image).ax
    assert first.figure.bbox.size == pytest.approx(second.figure.bbox.size)
    left, right = bp.panel(_image, wide, widths=[1, 1]).ax
    assert left.figure.bbox.width == pytest.approx(right.figure.bbox.width)
    # one row of maps is no taller than they can fill
    maps = bp.panel(_image, _image, wide.size(3.5, 7), wide, design="AB\nCD")
    image, _, tall, _ = maps.ax
    assert image.figure.bbox.height < 0.9 * tall.figure.bbox.height


def test_a_shape_over_two_columns_gets_no_more_than_it_can_fill(atoms) -> None:
    wide = atoms[1].size(8, 2.5)
    panel = bp.panel(_image, wide, _image, design="AAB\nCCB")
    assert panel.figure.get_figwidth() == pytest.approx(3.5 + 8, rel=0.03)
    image, bars, _ = panel.ax
    assert image.figure.bbox.width == pytest.approx(3.5 * image.figure.dpi, rel=0.03)
    assert bars.figure.bbox.width == pytest.approx(8 * bars.figure.dpi, rel=0.03)


def test_a_chain_is_one_row_or_column(atoms) -> None:
    a, b, c = atoms
    assert len((a | b | c).plots) == 3
    assert len((a / b / c).plots) == 3
    assert len(((a | b) / c).plots) == 2
    assert (a + b).spots == (a | b).spots
    assert len(((a | b).title(title="x") | c).plots) == 2


def test_options_of_a_panel(atoms) -> None:
    a, b, c = atoms
    tagged = bp.panel(a, b, c, design="AAB\nCCC", widths=[2, 1, 1], letters="A")
    at = _where(tagged)
    assert at["A"][0] < at["B"][0] and at["C"][1] < at["A"][1]
    assert at["B"][0] == pytest.approx(0.75, abs=0.02)
    assert "a" not in _where(bp.panel(a, b, letters=None))
    grid = _where(bp.panel(a, b, c, ncol=2))
    assert grid["c"][1] < grid["a"][1] == pytest.approx(grid["b"][1], abs=1e-3)
    assert len(tagged.ax) == 3
    with pytest.raises(ValueError, match="rectangular"):
        bp.panel(a, b, design="AB\nBA")
    with pytest.raises(ValueError, match="3 plots"):
        bp.panel(a, b, c, design="AB")
    with pytest.raises(ValueError, match="widths"):
        bp.panel(a, b, widths=[1, 2, 3])


def test_a_design_gives_each_letter_its_rows_and_columns(atoms) -> None:
    one, two = slice(0, 1), slice(1, 2)
    spots = bp.panel(*atoms, design="AB\nCC").spots
    assert spots == ((one, one), (one, two), (two, slice(0, 2)))


def test_sizes_and_shares_that_leave_no_room_are_refused(atoms) -> None:
    a, b, _ = atoms
    with pytest.raises(ValueError, match="`widths` needs 2 numbers above 0"):
        bp.panel(a, b, widths=[0, 1])
    with pytest.raises(ValueError, match="`heights` needs 1 numbers above 0"):
        bp.panel(a, b, heights=[-1])
    with pytest.raises(ValueError, match="`ncol` must be above 0"):
        bp.panel(a, b, ncol=0)
    for width, height in ((0, 2), (3, 0), (3, -1)):
        with pytest.raises(ValueError, match="above 0"):
            a.size(width, height)


def test_titles_sit_above_everything_and_line_up(atoms) -> None:
    a, b, _ = atoms
    named = a.title("Map", "8 donors") | b.title("Abundance")
    at = _where(named)
    assert at["Map"][1] == pytest.approx(at["Abundance"][1], abs=5e-3)
    assert at["a"][0] < at["Map"][0] == pytest.approx(at["8 donors"][0], abs=5e-3)
    assert max(at.values(), key=lambda p: p[1])[1] <= 1
    assert "Map" not in _where(a)  # the atom itself is left as it was


def test_a_title_of_several_lines_stays_in_its_figure(atoms) -> None:
    figure = atoms[1].title("One\ntwo", "three\nfour").figure
    figure.canvas.draw()
    title, under = (
        t.get_window_extent() for t in figure.findobj(Text) if "\n" in t.get_text()
    )
    assert under.y1 < title.y0 + 1 and title.y1 <= figure.bbox.y1


def test_edits_travel_with_the_atom(atoms) -> None:
    _, b, c = atoms
    changed = b.edit(lambda ax: ax.set_xlabel("n"))
    assert changed.ax.get_xlabel() == "n"
    assert (changed | c).ax[0].get_xlabel() == "n"
    assert b.ax.get_xlabel() == "Score"


def test_saved_in_our_style_whatever_the_settings(atoms, tmp_path) -> None:
    a, b, _ = atoms
    before = dict(plt.rcParams)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        (a | b).save(tmp_path / "panel.pdf")
    # whole TrueType fonts, which keep text editable
    assert b"/FontFile2" in (tmp_path / "panel.pdf").read_bytes()
    assert b"/Type3" not in (tmp_path / "panel.pdf").read_bytes()
    assert dict(plt.rcParams) == before
    assert a._repr_png_()[0].startswith(b"\x89PNG")


def _pixels(file) -> np.ndarray:
    with Image.open(file) as image:
        return np.asarray(image.convert("RGBA"))


# each file is the first save of a fresh plot: a second save can shift the layout
def test_jpeg_xl_has_the_pixels_of_the_png(obs, tmp_path) -> None:
    imagecodecs = pytest.importorskip("imagecodecs")
    for name in ("a.png", "a.jxl"):
        bp.pl.embedding_plot(obs, "umap", "cell_type").save(tmp_path / name)
    drawn = imagecodecs.jpegxl_decode((tmp_path / "a.jxl").read_bytes())
    assert np.array_equal(drawn, _pixels(tmp_path / "a.png")[..., :3])  # opaque
    assert (tmp_path / "a.jxl").stat().st_size < (tmp_path / "a.png").stat().st_size


def test_a_transparent_jpeg_xl_stays_transparent(atoms, tmp_path) -> None:
    imagecodecs = pytest.importorskip("imagecodecs")
    atoms[0].save(tmp_path / "a.jxl", dpi=100, transparent=True)
    drawn = imagecodecs.jpegxl_decode((tmp_path / "a.jxl").read_bytes())
    assert drawn.shape[2] == 4 and drawn[..., 3].min() == 0


def test_png_is_packed_without_loss(obs, tmp_path) -> None:
    plain, packed = tmp_path / "plain.png", tmp_path / "packed.png"
    with plt.style.context("bixverse_plots.nature"):
        bp.pl.embedding_plot(obs, "umap", "cell_type").figure.savefig(plain)
    bp.pl.embedding_plot(obs, "umap", "cell_type").save(packed)
    assert packed.stat().st_size < plain.stat().st_size
    assert np.array_equal(_pixels(packed), _pixels(plain))
    with Image.open(packed) as image:
        assert round(image.info["dpi"][0]) == 450


def test_a_notebook_gets_the_same_pixels_in_a_smaller_png(obs) -> None:
    with plt.style.context("bixverse_plots.nature"):
        plot = bp.pl.embedding_plot(obs, "umap", "cell_type")
        plot.figure.savefig(plain := io.BytesIO(), format="png", dpi=200)
    shown, size = bp.pl.embedding_plot(obs, "umap", "cell_type")._repr_png_()
    assert len(shown) < len(plain.getvalue())
    assert np.array_equal(_pixels(io.BytesIO(shown)), _pixels(plain))
    assert size == {"width": round(96 * plot.figure.get_figwidth())}


def _in_svg(svg: bytes) -> list[bytes]:
    return [base64.b64decode(i) for i in re.findall(rb'base64,\n([^"]+)"', svg)]


def test_the_images_in_an_svg_are_packed_without_loss(obs, tmp_path) -> None:
    with plt.style.context("bixverse_plots.nature"):
        plain = io.BytesIO()
        bp.pl.embedding_plot(obs, "umap", "cell_type").figure.savefig(
            plain, format="svg"
        )
    with plt.rc_context({"svg.image_inline": False}):  # we save one file, not two
        bp.pl.embedding_plot(obs, "umap", "cell_type").save(tmp_path / "a.svg")
    bp.pl.embedding_plot(obs, "umap", "cell_type").save(tmp_path / "a.svgz")
    svg = (tmp_path / "a.svg").read_bytes()
    before, after = _in_svg(plain.getvalue()), _in_svg(svg)
    assert len(before) == len(after) == 1
    assert len(after[0]) < len(before[0])
    assert np.array_equal(_pixels(io.BytesIO(before[0])), _pixels(io.BytesIO(after[0])))
    assert _in_svg(gzip.decompress((tmp_path / "a.svgz").read_bytes())) == after
    assert b">T cell (30)</text>" in svg


def test_an_svg_has_coordinates_to_a_thousandth_of_a_point(atoms, tmp_path) -> None:
    text = "P = 0.123456 of 0.1234567"  # what is written stays as it is
    atoms[2].edit(lambda ax: ax.set_xlabel(text)).save(tmp_path / "a.svg")
    svg = (tmp_path / "a.svg").read_text()
    assert text in svg
    places = re.findall(r' (?:d|x|y)="([^"]+)"', svg)
    decimals = [len(n) for place in places for n in re.findall(r"\.(\d+)", place)]
    assert len(decimals) > 100 and max(decimals) == 3


@pytest.mark.parametrize("kind", ["png", "pdf", "svg", "svgz"])
def test_a_save_that_fails_leaves_the_old_file(atoms, tmp_path, kind) -> None:
    (tmp_path / f"a.{kind}").write_bytes(b"old")
    with pytest.raises((TypeError, ValueError, AttributeError)):
        atoms[0].save(tmp_path / f"a.{kind}", metadata={"Date": object(), "No": 1})
    assert (tmp_path / f"a.{kind}").read_bytes() == b"old"


def test_the_options_of_savefig_reach_the_file(atoms, tmp_path) -> None:
    plot = atoms[0]
    plot.save(tmp_path / "a.png", dpi=100, transparent=True, metadata={"Title": "Map"})
    with Image.open(tmp_path / "a.png") as image:
        assert round(image.info["dpi"][0]) == 100 and image.info["Title"] == "Map"
        assert np.asarray(image.convert("RGBA"))[..., 3].min() == 0
        whole = image.size
    plot.save(str(tmp_path / "b"), dpi=100, bbox_inches="tight")  # no ending: a PNG
    with Image.open(tmp_path / "b.png") as image:
        assert image.size != whole
    plot.save(tmp_path / "c", format="svgz")
    assert b"<svg" in gzip.decompress((tmp_path / "c").read_bytes())


def test_the_heatmap_fits_in_a_panel(atoms) -> None:
    heatmap = _heatmap()
    at = _where(heatmap.title("Genes") | atoms[1])
    alone = _where(heatmap)
    assert {"gene0", "T cell (30)", "Genes", "b"} <= set(at)
    assert at["Genes"][1] > at["T cell (30)"][1]
    assert at["gene0"][0] < at["b"][0]
    assert "gene0" in alone


def test_every_public_plot_is_an_atom() -> None:
    names = bp.pl.__all__
    assert names == sorted(names) and all(n.endswith("_plot") for n in names)
    assert all(hasattr(getattr(bp.pl, n), "__wrapped__") for n in names)


def test_a_dot_in_the_design_leaves_room_even_as_a_whole_column(atoms) -> None:
    a, b, _ = atoms
    close = bp.panel(a, b).figure.get_size_inches()
    apart = bp.panel(a, b, design="A.B").figure.get_size_inches()
    assert apart[0] > close[0] + 1
    assert apart[1] == pytest.approx(close[1])


@pytest.mark.parametrize(("design", "place"), [("A.", 1), ("A\n.", 0)])
def test_a_dot_at_the_end_of_the_design_is_a_place_too(design, place) -> None:
    one = bp.panel(_image).figure.get_size_inches()
    two = bp.panel(_image, design=design).figure.get_size_inches()
    assert two[1 - place] == pytest.approx(2 * one[1 - place], rel=0.05)


def test_a_grey_line_makes_every_row_as_much_taller() -> None:
    plot = bp.panel(lambda ax: None).plots[0]
    a, b, c = (plot.title("Name") for _ in range(3))
    plain = bp.panel(a, b, c, design="AB\nCC").figure.get_figheight()
    lower = bp.panel(a, b, c.title("Name", "n = 8"), design="AB\nCC")
    assert lower.figure.get_figheight() == pytest.approx(plain + 18 / 72)
    beside = bp.panel(a, b.title("Name", "n = 8"), c, design="AB\nCC")
    assert beside.figure.get_figheight() == pytest.approx(plain + 18 / 72)


def test_panel_letters_are_8_pt_bold(atoms) -> None:
    a, b, _ = atoms
    letters = [t for t in (a | b).figure.findobj(Text) if t.get_text() in ("a", "b")]
    assert [(t.get_fontsize(), t.get_fontweight()) for t in letters] == [
        (8, "bold")
    ] * 2


def _box(ax) -> np.ndarray:
    """x0, y0, x1, y1 of the drawn axes, in pixels."""
    ax.figure.get_figure(root=True).canvas.draw()
    return ax.get_window_extent().extents


def _plain(plot: bp.Plot) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        plot.figure.canvas.draw()


def test_axes_line_up_across_plots(atoms) -> None:
    _, b, c = atoms
    long = b.edit(lambda ax: ax.set_yticks([0], ["a very long cell type name"]))
    top, bottom = (long / c).ax
    assert _box(top)[[0, 2]] == pytest.approx(_box(bottom)[[0, 2]], abs=1)
    tall = c.edit(lambda ax: ax.set_xlabel("one\ntwo\nthree\nfour"))
    left, right = (b | tall).ax
    assert _box(left)[[1, 3]] == pytest.approx(_box(right)[[1, 3]], abs=1)
    _plain(long / c)


def test_one_legend_for_the_panel(atoms) -> None:
    a, _, c = atoms
    own = bp.panel(a, a, c)
    one = bp.panel(a, a, c, legend="right")
    assert all(ax.get_legend() is None for ax in one.ax)
    (shared,) = one.figure.findobj(Legend)
    assert sorted(t.get_text() for t in shared.get_texts()) == ["B cell", "T cell"]
    assert one.figure.get_figwidth() < own.figure.get_figwidth() - 0.5
    assert shared.get_window_extent().x1 <= one.figure.bbox.x1
    _plain(one)
    below = bp.panel(a, c, legend="bottom")
    (under,) = below.figure.findobj(Legend)
    assert under.get_window_extent().y1 < min(_box(ax)[1] for ax in below.ax)
    _plain(below)


def test_a_colour_key_with_a_title_is_gathered_but_a_size_key_stays(obs) -> None:
    split = bp.pl.violin_plot(obs, "cell_type", "dim_1", split_by="sample")
    dots = bp.pl.dot_plot(
        pl.DataFrame(
            {
                "group": ["T cell", "B cell"],
                "gene": ["CD3D"] * 2,
                "mean_exp": [1.0, 0.0],
                "scaled_exp": [1.0, 0.0],
                "pct_exp": [80.0, 10.0],
            }
        ),
        ["CD3D"],
        "cell_type",
    )
    three = bp.panel(split, split, dots, legend="right").figure
    titles = [leg.get_title().get_text() for leg in three.findobj(Legend)]
    assert sorted(titles) == ["", "% of cells"]
    own = bp.panel(split, split).figure
    one = bp.panel(split, split, legend="right").figure
    assert one.get_figwidth() < own.get_figwidth() - 0.2


def test_a_shared_legend_refuses_two_colours_for_one_name(obs, atoms) -> None:
    red = bp.pl.embedding_plot(
        obs, "umap", "cell_type", colours={"T cell": "red", "B cell": "blue"}
    )
    with pytest.raises(ValueError, match="two colours"):
        _ = bp.panel(atoms[0], red, legend="right").figure


def test_shared_axes_have_the_same_limits_and_one_set_of_labels(atoms) -> None:
    _, b, c = atoms
    few = b.edit(lambda ax: ax.set_xlim(1, 40))
    many = b.edit(lambda ax: ax.set_xlim(2, 400))
    left, right = bp.panel(few, many, share="y").ax
    assert right.get_ylim() == left.get_ylim()
    assert left.get_yticklabels() and not right.get_yticklabels()
    top, bottom = bp.panel(few, many, ncol=1, share="x").ax
    assert top.get_xlim() == bottom.get_xlim() == (1, 400)
    assert bottom.get_xlabel() and not top.get_xlabel()
    with pytest.raises(ValueError, match="share"):
        _ = bp.panel(b, c, share="y").figure  # cell types against per cent


def test_a_plot_of_one_small_multiple_shares_its_axis_too(obs) -> None:
    violin = bp.pl.violin_plot(obs, "cell_type", "dim_1")
    box = bp.pl.box_plot(obs, "sample", "dim_1").each(lambda ax: ax.set_ylim(-9, 9))
    (left,), (right,) = bp.panel(violin, box, share="y").ax
    assert left.get_ylim() == right.get_ylim() == (-9, 9)
    assert left.get_ylabel() and not right.get_ylabel()
    left.set_ylim(0, 1)
    assert right.get_ylim() == (0, 1)
    # nothing in common to share: each keeps its own
    assert bp.panel(_heatmap(), violin, share="y").ax[1][0].get_ylabel()


def test_a_map_shares_no_axis_it_has_none_to_see(obs, atoms) -> None:
    violin = bp.pl.violin_plot(obs, "cell_type", "dim_1")
    _, (left,), (right,) = bp.panel(atoms[0], violin, violin, share="y").ax
    assert left.get_ylabel() and not right.get_ylabel()
    other = bp.pl.violin_plot(obs, "cell_type", "dim_2")
    (left,), (right,) = bp.panel(violin, other, share="y").ax
    assert [left.get_ylabel(), right.get_ylabel()] == ["Dim 1", "Dim 2"]
    assert not right.yaxis.get_tick_params()["labelleft"]


def test_each_changes_every_plot(atoms) -> None:
    _, b, c = atoms
    both = bp.panel(b, b / c).each(lambda ax: ax.set_title("x"))
    first, (second, third) = both.ax
    assert [ax.get_title() for ax in (first, second, third)] == ["x"] * 3
    assert b.each(lambda ax: ax.set_title("y")).ax.get_title() == "y"


def test_your_own_function_is_a_part_of_a_panel(atoms) -> None:
    def mine(ax) -> None:
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("mine")

    for mixed in (atoms[1] | mine, mine | atoms[1], bp.panel(mine, atoms[1])):
        assert len(mixed.ax) == 2
        assert {"mine", "a", "b"} <= set(_where(mixed))
    _plain(atoms[1] / mine)


def test_sizes_by_name_and_width_alone(atoms) -> None:
    a, b, _ = atoms
    natural = (a | b).figure.get_size_inches()
    assert (a | b).size("page").figure.get_size_inches() == pytest.approx(
        [7.2, natural[1]]
    )
    assert b.size("column", 2).figure.get_size_inches() == pytest.approx([3.5, 2])


def _heatmap() -> bp.Plot:
    rng = np.random.default_rng(0)
    genes = [f"gene{i}" for i in range(6)]
    cells = pl.DataFrame(
        {
            "cell_type": ["T cell", "B cell"] * 30,
            **{g: rng.normal(size=60) for g in genes},
        }
    )
    return bp.pl.heatmap_plot(cells, genes, "cell_type", max_cells_per_group=None)


def _counted(plot: bp.Plot) -> tuple[bp.Plot, list[int]]:
    """The plot, and a list that grows each time its recipe runs."""
    runs: list[int] = []
    return replace(plot, recipe=lambda: (runs.append(1), plot.recipe())[1]), runs


def _asking(seen: list[np.ndarray]) -> Callable[[Axes], None]:
    """A part that needs its final size, as plots that place labels do."""

    def draw(ax: Axes) -> None:
        ax.plot([0, 1], [0, 1])
        ax.figure.canvas.draw()
        seen.append(np.r_[ax.get_window_extent().extents, ax.get_xlim(), ax.get_ylim()])

    return draw


def test_no_plot_runs_more_often_than_needed(atoms) -> None:
    (a, seen_a), (b, seen_b), (c, seen_c) = (_counted(p) for p in atoms)
    # to ask for its size, to see its shape and to draw, however deep it is nested
    ((a | b) / c).figure
    assert [len(seen_a), len(seen_b), len(seen_c)] == [3, 3, 3]
    # size, shape and legend are known by now
    bp.panel(a | b, c, ncol=1, legend="bottom").figure
    assert [len(seen_a), len(seen_b), len(seen_c)] == [4, 4, 4]
    bp.panel(a, b).figure
    assert len(seen_b) == 5


def test_building_a_panel_renders_nothing(atoms, monkeypatch) -> None:
    def fail(*_, **__) -> None:
        raise AssertionError("rendered")

    monkeypatch.setattr(RendererAgg, "draw_text", fail)
    bp.panel(*atoms, _asking([]), legend="bottom", ncol=2).figure
    bp.panel(_asking([])).plots[0].figure
    with pytest.raises(AssertionError, match="rendered"):
        atoms[0].figure.canvas.draw()  # a finished one is drawn as ever


def test_a_plot_that_places_labels_gets_its_final_frame_first(atoms) -> None:
    seen: list[np.ndarray] = []
    long = atoms[1].edit(lambda ax: ax.set_yticks([0], ["a very long cell type name"]))
    names, labelled = (long / _asking(seen)).ax
    assert len(seen) == 1  # until then it stopped where it asked
    assert seen[0][:4] == pytest.approx(_box(labelled), abs=0.5)
    assert _box(names)[0] == pytest.approx(_box(labelled)[0], abs=1)


def test_a_plot_that_places_labels_keeps_its_width_at_the_right(atoms) -> None:
    counts = atoms[1].edit(lambda ax: ax.text(1.2, 0.5, "n", transform=ax.transAxes))
    above, labelled = (counts / _asking([])).ax
    assert _box(labelled)[2] > _box(above)[2] + 20


def test_labels_are_placed_for_the_limits_that_edits_and_share_set() -> None:
    seen: list[np.ndarray] = []
    asks = _asking(seen)
    wide = bp.panel(asks, asks, share="y").plots
    bp.panel(
        wide[0].edit(lambda ax: ax.set_ylim(-5, 1)),
        wide[1].edit(lambda ax: ax.set_xlim(-3, 3)),
        share="y",
    ).figure
    assert [s[6:].tolist() for s in seen] == [[-5, 1.05]] * 2
    assert seen[1][4:6].tolist() == [-3, 3]
    seen.clear()
    (bp.panel(asks) | asks).each(lambda ax: ax.set_xlim(-8, 8)).figure
    assert [s[4:6].tolist() for s in seen] == [[-8, 8]] * 2


def test_what_is_drawn_after_the_labels_has_room_too() -> None:
    def late(ax: Axes) -> None:
        ax.figure.canvas.draw()
        ax.set_title("two\nlines")

    panel = bp.panel(late)
    (ax,) = panel.ax
    panel.figure.canvas.draw()
    assert ax.title.get_window_extent().y1 <= ax.figure.bbox.y1


def test_an_edit_of_the_labels_still_works() -> None:
    def labels(ax: Axes) -> None:
        ax.figure.canvas.draw()
        ax.text(0, 0, "gene")

    (ax,) = bp.panel(
        bp.panel(labels).plots[0].edit(lambda a: a.texts[0].set_color("r"))
    ).ax
    assert ax.texts[0].get_color() == "r"


def test_heatmaps_line_up_with_their_neighbours(atoms) -> None:
    board, beside, under = bp.panel(_heatmap(), atoms[1], atoms[2], design="AB\nCC").ax
    tiles = np.array([_box(ax) for ax in np.ravel(board.get_main_ax())])
    assert _box(beside)[[1, 3]] == pytest.approx(tiles[0][[1, 3]], abs=1)
    assert _box(under)[0] == pytest.approx(tiles[:, 0].min(), abs=1)
    # its bars and key are to the right of the tiles, so nothing shrinks to those
    assert _box(under)[2] > tiles[:, 2].max() + 20


def test_a_heatmap_ends_where_a_slightly_shorter_plot_in_its_column_does(atoms) -> None:
    keyed = atoms[1].edit(
        lambda ax: ax.annotate(
            "k", (1, 0.5), (60, 0), xycoords="axes fraction",
            textcoords="offset points",
        )
    )  # fmt: skip
    board, under = (_heatmap() / keyed).ax
    tiles = np.array([_box(ax) for ax in np.ravel(board.get_main_ax())])
    assert _box(under)[[0, 2]] == pytest.approx(
        [tiles[:, 0].min(), tiles[:, 2].max()], abs=1
    )


def test_a_heatmap_that_shrinks_stays_in_one_piece(atoms) -> None:
    tall = atoms[1].edit(lambda ax: ax.set_xlabel("\n".join("a long axis")))
    board, beside = (_heatmap() | tall).size(7, 4).ax
    parts = np.array([_box(ax) for ax in board.figure.axes])
    tiles = np.array([_box(ax) for ax in np.ravel(board.get_main_ax())])
    assert _box(beside)[[1, 3]] == pytest.approx(tiles[0][[1, 3]], abs=1)
    # the names and the bar are still exactly as tall as the tiles
    same = np.isclose(parts[:, [1, 3]], tiles[0][[1, 3]], atol=0.5).all(axis=1)
    assert same.sum() >= 4  # two boards of tiles, names, bar
    # and the grey strip is still just above the tiles
    gap = (parts[:, 1] - tiles[0][3]) / board.figure.dpi
    assert ((gap > 0) & (gap < 0.05)).any()


def test_small_multiples_line_up_with_their_neighbours(obs, atoms) -> None:
    metrics = {c: obs[c].to_numpy() for c in ("dim_1", "dim_2")}
    qc = bv.qc.run_cell_qc(metrics, np.arange(50), groups=obs["sample"].to_list())
    several = bp.pl.violin_plot(qc)
    long = atoms[1].edit(lambda ax: ax.set_yticks([0], ["a very long cell type name"]))
    facets, under = (several / long).ax
    boxes = np.array([_box(ax) for ax in facets])
    assert boxes[:, 0].min() == pytest.approx(_box(under)[0], abs=1)
    assert boxes[:, 2].max() == pytest.approx(_box(under)[2], abs=1)
    assert boxes[0, 2] < boxes[1, 0]


def test_a_map_sits_right_under_its_heading(atoms) -> None:
    named = atoms[0].title("Map")
    gaps = []
    for height in (2, 4, 6):
        panel = bp.panel(named).size(2.9, height)
        (ax,) = panel.ax
        gaps.append(
            _where(panel)["Map"][1] * height * 72 - _box(ax)[3] * 72 / ax.figure.dpi
        )
    assert gaps == pytest.approx([gaps[0]] * 3, abs=1)


def test_a_heading_is_as_far_from_its_plot_in_a_figure_of_any_height(atoms) -> None:
    gaps = []
    for height in (3, 9):
        panel = bp.panel(atoms[1].title("Name")).size(4, height)
        at, dpi = _where(panel)["Name"][1] * height, panel.figure.dpi
        gaps.append(at - panel.ax[0].get_tightbbox().y1 / dpi)
    assert gaps[0] == pytest.approx(gaps[1], abs=0.01)


def test_no_letters_takes_no_room_in_nested_panels(atoms) -> None:
    a, b, _ = atoms
    flat = bp.panel(a, b, letters=None).figure.get_figheight()
    assert bp.panel(a | b, letters=None).figure.get_figheight() == pytest.approx(flat)


def test_a_shared_legend_makes_room_in_nested_panels_too(atoms) -> None:
    a, _, c = atoms
    flat = bp.panel(a, a, c, design="AB\nCC", legend="bottom")
    nested = bp.panel(a | a, c, ncol=1, legend="bottom")
    assert nested.figure.get_figwidth() == pytest.approx(flat.figure.get_figwidth())
    assert not nested.ax[0][0].get_legend()


def test_a_shared_legend_wraps_to_the_width_the_figure_has(atoms, nature) -> None:
    long = {"T cell": "T cell with a long name", "B cell": "B cell with a long name"}
    named = [
        p.edit(lambda ax: [t.set_text(long[re.sub(r" \(.*", "", t.get_text())])
                           for t in ax.get_legend().get_texts()])
        for p in (atoms[0], atoms[2])
    ]  # fmt: skip
    panel = bp.panel(*named, ncol=1, legend="bottom").size(2.2, 7)
    (legend,) = panel.figure.findobj(Legend)
    box = legend.get_window_extent()
    assert box.x0 >= 0 and box.x1 <= panel.figure.bbox.x1


def test_nested_plots_share_an_axis_too(atoms) -> None:
    _, b, c = atoms
    few = b.edit(lambda ax: ax.set_xlim(1, 40))
    many = b.edit(lambda ax: ax.set_xlim(2, 400))
    (left, right), _ = bp.panel(few | many, c, ncol=1, share="y").ax
    assert left.get_yticklabels() and not right.get_yticklabels()
    inner = bp.panel(few, many, ncol=1, share="x")  # shares, as the outer does
    (first, _), last = bp.panel(inner, few, ncol=1, share="x").ax
    assert first.get_xlim() == last.get_xlim() == (1, 400)
    top, bottom = bp.panel(bp.panel(few), many, ncol=1, share="x").ax
    assert top[0].get_xlim() == bottom.get_xlim() == (1, 400)
    top[0].set_xlim(3, 30)  # linked, as axes that matplotlib shares are
    assert bottom.get_xlim() == (3, 30)


def test_a_plot_without_enough_room_is_named(atoms) -> None:
    _, b, c = atoms
    wide = b.edit(lambda ax: ax.set_yticks([0], ["n" * 60])).title("Abundance")
    with pytest.raises(ValueError, match=r"b \(Abundance\)"):
        bp.panel(c, wide).size(5, 3).figure
    with pytest.raises(ValueError, match="plot a"):
        bp.panel(b).size(3, 0.3).figure


def test_every_save_gives_the_same_picture(atoms, tmp_path) -> None:
    for name, plot in enumerate([*atoms, atoms[0] | atoms[1]]):
        files = [tmp_path / f"{name}_{i}.png" for i in range(3)]
        for file in files:
            plot.save(file)
        assert len({file.read_bytes() for file in files}) == 1


def test_a_change_after_the_first_save_still_gets_room(atoms, tmp_path) -> None:
    _, abundance, _ = atoms
    abundance.save(tmp_path / "first.png")
    abundance.ax.set_xlabel("one\ntwo\nthree\nfour")
    abundance.save(tmp_path / "second.png")
    assert abundance.ax.xaxis.label.get_window_extent().y0 >= 0


def test_a_plot_lines_up_under_one_with_long_names_too() -> None:
    def names(ax) -> None:
        ax.barh([f"Regulation of the interferon gamma pathway {i}" for i in "ab"], 1)

    def image(ax) -> None:  # of a fixed shape, which would lose height as well
        ax.imshow(np.eye(3))

    named, line, picture = (
        bp.panel(names, lambda ax: ax.plot([1, 2]), image, ncol=1).size(3.5, 7).ax
    )
    assert _box(line)[0] == pytest.approx(_box(named)[0], abs=1)
    assert _box(picture)[0] < _box(named)[0]


def test_a_shared_legend_leaves_the_key_of_a_volcano(atoms) -> None:
    genes = pl.DataFrame(
        {
            "feature_id": [f"g{i}" for i in range(40)],
            "log_fc": np.linspace(-3, 3, 40),
            "fdr": np.tile([1e-6, 0.5], 20),
        }
    )
    volcano = bp.pl.volcano_plot(genes, n_genes=0)
    alone = volcano.ax.get_legend()
    panel = bp.panel(atoms[0], atoms[1], volcano, legend="right").size("page")
    kept = panel.ax[2].get_legend()
    assert [t.get_text() for t in kept.get_texts()] == [
        t.get_text() for t in alone.get_texts()
    ]
    (gathered,) = [
        k for f in panel.figure.subfigs for k in f.findobj(Legend) if k is not kept
    ]
    assert not any("Up" in t.get_text() for t in gathered.get_texts())


def test_a_heatmap_keeps_the_width_its_headers_were_made_for(sc) -> None:
    pytest.importorskip("marsilea")
    heat = bp.pl.heatmap_plot(sc, ["g0", "g20", "g40"], "cell_type")
    # its long names push the frame far to the right
    long = pl.DataFrame({"type": ["A subtype of the cells of peripheral blood"] * 9})

    def across(plot: bp.Plot, i: int) -> float:
        board = np.ravel(plot.size("column", 6).ax)[i]
        tiles = [ax.get_window_extent() for ax in np.ravel(board.get_main_ax())]
        return tiles[-1].x1 - tiles[0].x0

    alone = across(bp.panel(heat), 0)
    assert across(
        bp.pl.bar_plot(_scores(long.rename({"type": "cell_type"}))) / heat, 1
    ) > (0.9 * alone)


def test_a_shared_legend_lists_a_numbered_type_once() -> None:
    names = [f"activated T cell state {i:02d}" for i in range(14)]
    cells = pl.DataFrame(
        {
            "dim_1": [float(i // 20) for i in range(280)],
            "dim_2": [float(i % 20) for i in range(280)],
            "cell_type": [n for n in names for _ in range(20)],
            "sample": ["s1", "s2"] * 140,
        }
    )
    atlas = bp.pl.embedding_plot(cells, "umap", "cell_type", labels=True)
    mix = bp.pl.composition_plot(cells, "cell_type", "sample")
    # the legend has numbers when the boxes on the map have them, at any size
    panel = bp.panel(atlas, mix, legend="bottom")
    for sized, numbered in (
        (panel, True),
        (panel.size("column", 6), True),
        (panel.size(12, 9), False),  # here the map has room for the names
    ):
        figure = sized.figure
        (shared,) = figure.findobj(Legend)
        said = [t.get_text() for t in shared.get_texts()]
        assert len(said) == 14
        boxes = [t for t in figure.findobj(Text) if t.get_bbox_patch() is not None]
        assert {t.get_text().isdigit() for t in boxes} == {numbered}
        assert {bool(re.match("\u2007*[0-9]+  ", n)) for n in said} == {numbered}
    other = bp.pl.composition_plot(
        cells, "cell_type", "sample", colours=dict.fromkeys(names, "red")
    )
    with pytest.raises(ValueError, match="two colours"):
        _ = bp.panel(atlas, other, legend="right").figure


def test_a_number_in_brackets_is_part_of_a_name(obs: pl.DataFrame) -> None:
    kinds = obs.with_columns(cell_type=pl.Series(["c (0)"] * 30 + ["c (1)"] * 20))
    mix = bp.pl.composition_plot(kinds, "cell_type", "sample")
    (shared,) = bp.panel(mix, legend="right").figure.findobj(Legend)
    assert sorted(t.get_text() for t in shared.get_texts()) == ["c (0)", "c (1)"]


def test_a_shared_legend_takes_error_bars_and_hollow_dots() -> None:
    def errors(ax: Axes) -> None:
        ax.errorbar([0, 1], [0, 1], 0.1, label="e")
        ax.scatter([0, 1], [0, 1], facecolors="none", edgecolors="k", label="h")
        ax.legend()

    def bars(ax: Axes) -> None:
        ax.bar([0], [1], label="b")
        ax.legend()

    (shared,) = bp.panel(errors, bars, legend="right").figure.findobj(Legend)
    assert sorted(t.get_text() for t in shared.get_texts()) == ["b", "e", "h"]


@pytest.mark.parametrize("share", [0.8, 0.91, 0.94])
def test_a_narrower_map_leaves_room_for_its_legend(obs, share: float) -> None:
    cells = obs.with_columns(cell_type=pl.col("cell_type") + " of a long name")
    plot = bp.pl.embedding_plot(cells, "umap", "cell_type")
    plot = plot.size(share * plot.figure.get_figwidth())
    plot.figure.canvas.draw()
    assert isinstance(plot.ax, Axes)
    legend = plot.ax.get_legend()
    assert legend is not None
    assert legend.get_window_extent().x1 <= plot.figure.bbox.x1


@pytest.mark.parametrize("width", [1.85, 3])
def test_the_title_of_a_colour_bar_is_inside_the_figure(width: float) -> None:
    rng = np.random.default_rng(0)
    cells = pl.DataFrame(
        {
            "sample": ["a"] * 400,
            "nnz": rng.integers(200, 3000, 400),
            "mito": rng.uniform(0, 0.04, 400),
        }
    )
    figure = bp.pl.mito_plot(cells, "sample").size(width, 2).figure
    (title,) = [t for t in figure.findobj(Text) if t.get_text().startswith("Cells per")]
    figure.canvas.draw()
    assert title.get_window_extent().x1 <= figure.bbox.x1


def test_save_takes_a_size_and_a_layout(atoms, tmp_path) -> None:
    plot = atoms[0].title("Cells")
    plot.save(tmp_path / "a.png", width=10, height=8, dpi=50)
    with Image.open(tmp_path / "a.png") as image:
        assert image.size == (500, 400)  # the file, its title included
    plot.save(tmp_path / "b.png", layout="tight")
    assert type(plot.figure.get_layout_engine()).__name__ == "_Steady"


def test_legends_move_with_the_options_of_matplotlib(atoms) -> None:
    umap, bars, _ = atoms
    moved = umap.legend(loc="outside lower center", ncols=2)
    assert not moved.ax.get_legend()
    (legend,) = moved.figure.findobj(Legend)
    assert legend._ncols == 2
    assert [t.get_text() for t in legend.get_texts()] == ["B cell (20)", "T cell (30)"]
    assert (umap | bars).legend(loc="lower left").figure.findobj(Legend)
    with pytest.raises(ValueError, match="no matplotlib legend"):
        bars.legend(loc="upper left").figure


def test_a_moved_legend_stays_with_its_plot(atoms) -> None:
    umap, bars, _ = atoms
    moved = umap.legend(loc="lower left")
    both = bp.panel(moved, bars, legend="bottom").figure
    assert "B cell (20)" in [
        t.get_text() for k in both.findobj(Legend) for t in k.texts
    ]


def test_save_keeps_the_height_of_size_and_tight_wants_one_plot(
    atoms, tmp_path
) -> None:
    umap, bars, _ = atoms
    umap.size(8, 6).save(path=tmp_path / "a.png", width=5, dpi=50)
    with Image.open(tmp_path / "a.png") as saved:
        assert saved.size == (250, 300)
    with pytest.raises(ValueError, match="cuts off"):
        (umap | bars).save(path=tmp_path / "b.png", layout="tight")


def _size(ax: Axes) -> np.ndarray:
    ax.apply_aspect()
    box = ax.get_window_extent()
    return np.array([box.width, box.height]) / ax.figure.dpi


def _long(obs: pl.DataFrame) -> pl.DataFrame:
    return obs.with_columns(cell_type=pl.col("cell_type") + " of a rather long name")


@pytest.mark.parametrize("width", [None, 6.0])
def test_maps_are_equally_big_whatever_their_legends_take(obs, width) -> None:
    wide = bp.pl.embedding_plot(_long(obs), "umap", "cell_type")
    slim = bp.pl.embedding_plot(obs, "umap", "sample")
    panel = wide | slim.title("Two lines\nof title")
    left, right = (panel.size(width) if width else panel).ax
    assert _size(left) == pytest.approx(_size(right), rel=0.03)


def test_the_same_legend_is_written_once(obs, atoms) -> None:
    umap, _, composition = atoms
    fewer = bp.pl.embedding_plot(obs.head(40), "umap", "cell_type")  # other counts
    assert len((umap | umap).figure.findobj(Legend)) == 1
    assert len((umap | fewer).figure.findobj(Legend)) == 2
    (kept,) = (umap | composition).figure.findobj(Legend)
    assert [t.get_text() for t in kept.get_texts()] == ["B cell (20)", "T cell (30)"]


def test_a_wide_legend_under_a_map_stays_in_its_place(obs) -> None:
    moved = bp.pl.embedding_plot(_long(obs), "umap", "cell_type")
    moved = moved.legend(loc="outside lower center", ncols=2)
    panel = moved | bp.pl.embedding_plot(obs, "umap", "dim_1")
    for plot in (panel, moved):
        figure = plot.figure
        figure.canvas.draw()
        (legend,) = figure.findobj(Legend)
        box = legend.get_window_extent()
        assert box.x0 >= 0 and box.x1 <= figure.bbox.x1
    right = panel.ax[1].get_window_extent()
    (legend,) = panel.figure.findobj(Legend)
    assert legend.get_window_extent().x1 <= right.x0


def test_a_narrowed_panel_puts_a_big_legend_under_its_maps(obs) -> None:
    named = bp.pl.embedding_plot(_long(obs), "umap", "cell_type")
    panel = named | bp.pl.embedding_plot(obs, "umap", "dim_1")
    for width, under in ((None, False), (3.5, True)):
        shown = panel.size(width) if width else panel
        (legend,) = shown.figure.findobj(Legend)
        shown.figure.canvas.draw()
        frame = shown.ax[0].get_window_extent()
        assert bool(legend.get_window_extent().y1 <= frame.y0 + 1) is under
    left, right = panel.size(3.5).ax
    assert _size(left) == pytest.approx(_size(right), rel=0.05)


def test_widths_count_also_in_a_narrowed_panel(obs) -> None:
    a = bp.pl.embedding_plot(obs, "umap", "cell_type")
    b = bp.pl.embedding_plot(obs, "umap", "sample")
    left, right = bp.panel(a, b, widths=[1, 3]).size(8, 3).ax
    assert _size(left)[0] < 0.8 * _size(right)[0]


def test_legends_that_say_something_else_all_stay(atoms) -> None:
    def lines(style: str) -> bp.Plot:
        def draw(ax: Axes) -> None:
            ax.plot([0, 1], [0, 1], style, color="red", label="a")
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1))

        return bp.panel(draw).plots[0]

    assert len((lines("-") | lines("--")).figure.findobj(Legend)) == 2
    umap = atoms[0]
    titled = (umap | umap).edit(
        lambda axes: [ax.get_legend().set_title("Type") for ax in axes]
    )
    assert len(titled.figure.findobj(Legend)) == 2  # an edit finds them all


def test_labels_do_not_stop_a_legend_from_being_written_once(obs, atoms) -> None:
    named = bp.pl.embedding_plot(obs, "umap", "cell_type", labels=True)
    assert len((atoms[0] | named).figure.findobj(Legend)) == 1


@pytest.mark.parametrize("columns", [None, 8])
def test_a_legend_under_a_plot_folds_to_its_width(obs, columns) -> None:
    plot = bp.pl.embedding_plot(_long(obs), "umap", "cell_type")
    kwargs = {"ncols": columns} if columns else {}
    moved = plot.legend(loc="outside lower center", **kwargs)
    for one in (plot, moved):
        one.figure.canvas.draw()
    # the room beside the map goes with the legend, and the map keeps its size
    assert moved.figure.get_figwidth() < plot.figure.get_figwidth()
    assert _size(moved.ax) == pytest.approx(_size(plot.ax), rel=0.05)
    # also beside a map with a colour bar, which needs that room
    pair = moved | bp.pl.embedding_plot(obs, "umap", "dim_1")
    pair.figure.canvas.draw()
    assert (_size(pair.ax[0]) >= 0.95 * _size(moved.ax)).all()
    (legend,) = moved.figure.findobj(Legend)
    assert legend.get_window_extent().width <= moved.figure.bbox.width


def _named(obs: pl.DataFrame, more: str) -> bp.Plot:
    cells = obs.with_columns(cell_type=pl.col("cell_type") + more)
    return bp.pl.embedding_plot(cells, "umap", "cell_type")


def _covered(figure: Figure) -> bool:
    """Whether a legend is off the page or over a plot that is not its own."""
    figure.canvas.draw()
    for legend in figure.findobj(Legend):
        box = legend.get_window_extent()
        if box.x0 < -1 or box.y0 < -1 or box.x1 > figure.bbox.x1 + 1:
            return True
        for ax in figure.axes:
            frame = ax.get_window_extent()
            wide = min(box.x1, frame.x1) - max(box.x0, frame.x0)
            high = min(box.y1, frame.y1) - max(box.y0, frame.y0)
            if wide > 3 and high > 3:
                return True
    return False


@pytest.mark.parametrize("width", [None, "column"])
def test_a_legend_wider_than_its_map_goes_under_it(obs, width) -> None:
    plot = _named(obs, " cell of the peripheral blood, " + "memory and naive " * 3)
    plot = plot.size(width) if width else plot
    figure = plot.figure
    assert not _covered(figure)
    assert isinstance(plot.ax, Axes)
    assert _size(plot.ax)[0] > 0.6 * figure.get_figwidth()


def test_a_name_wider_than_its_place_is_wrapped(obs) -> None:
    named = _named(obs, " cell of the peripheral blood, memory and naive alike")
    panel = (named | _named(obs, "s")).size("column")
    assert not _covered(panel.figure)
    (long, _) = panel.figure.findobj(Legend)
    assert any("\n" in text.get_text() for text in long.get_texts())


def test_legends_put_under_maps_of_a_narrowed_panel_cover_nothing(obs) -> None:
    many = obs.with_columns(sample=pl.format("donor {}", pl.int_range(pl.len()) % 16))
    below = {"loc": "outside lower center"}
    first = bp.pl.embedding_plot(obs, "umap", "cell_type").legend(**below)
    second = bp.pl.embedding_plot(many, "umap", "sample").legend(**below)
    panel = (first | second).size("column")
    assert not _covered(panel.figure)
    left, _ = panel.ax
    assert _size(left)[0] > 1  # the figure grew for them, the maps did not shrink


def test_two_plots_of_one_kind_get_data_of_one_size(obs) -> None:
    bars = bp.pl.composition_plot(_long(obs), "cell_type", "sample")
    panel = (bars | bars).size("page")
    panel.figure.canvas.draw()
    left, right = panel.ax
    assert _size(left)[0] == pytest.approx(_size(right)[0], rel=0.04)


@pytest.mark.parametrize("where", ["right", "bottom"])
def test_the_key_of_a_stack_reads_first_to_last_in_a_row(where) -> None:
    def stack(ax: Axes) -> None:
        keys = [Patch(color=c, label=n) for n, c in (("2", "red"), ("1", "blue"))]
        legend = ax.legend(handles=keys, loc="center left", bbox_to_anchor=(1, 0.5))
        legend.set_gid("stacked")

    (shared,) = bp.panel(stack, stack, legend=where).figure.findobj(Legend)
    names = [t.get_text() for t in shared.get_texts()]
    assert names == (["1", "2"] if where == "bottom" else ["2", "1"])
    moved = bp.panel(stack).plots[0].legend(loc="outside lower center")
    (legend,) = moved.figure.findobj(Legend)
    assert [t.get_text() for t in legend.get_texts()] == ["1", "2"]


def test_a_gap_between_lineages_is_no_entry_of_the_legend(obs) -> None:
    lineages = {"T": ["T cell"], "B": ["B cell"]}
    bars = bp.pl.composition_plot(obs, "cell_type", "sample", lineages=lineages)
    umap = bp.pl.embedding_plot(obs, "umap", "cell_type", lineages=lineages)
    assert len((bars | umap).figure.findobj(Legend)) == 1
    (shared,) = bp.panel(bars, umap, legend="bottom").figure.findobj(Legend)
    assert all(text.get_text() for text in shared.get_texts())


@pytest.mark.parametrize("place", ["outside lower center", "outside upper center"])
def test_a_legend_does_not_hide_the_label_of_all_axes(place) -> None:
    def draw(ax: Axes) -> None:
        ax.plot([0, 1], [0, 1], label="a line")
        ax.figure.supxlabel("Pseudotime")
        ax.legend()

    figure = bp.panel(draw).plots[0].legend(loc=place).figure
    figure.canvas.draw()
    (legend,) = figure.findobj(Legend)
    said = [t for t in figure.findobj(Text) if "Pseudotime" in t.get_text()]
    (label,) = [t for t in said if t.get_window_extent().width > 0]
    if "lower" in place:  # it is the heading of the legend
        assert legend.get_title().get_text() == "Pseudotime"
    else:
        box = legend.get_window_extent()
        assert label.get_window_extent().y1 <= box.y0


def test_a_key_beside_a_map_keeps_its_room_when_the_colours_go(obs) -> None:
    def draw(ax: Axes) -> None:
        ax.scatter(obs["dim_1"], obs["dim_2"])
        ax.set_aspect("equal")
        ax.set_axis_off()
        key = ax.legend(
            handles=[Patch(label="Cells per metacell")],
            loc="lower left",
            bbox_to_anchor=(1, 0),
        )
        key.set_gid("key")
        ax.add_artist(key).set_clip_on(False)
        ax.legend(
            handles=[Patch(label="a rather long name of a cell type")],
            loc="upper left",
            bbox_to_anchor=(1, 1),
        )

    one = bp.panel(draw).plots[0]
    panel = one | one
    assert not _covered(panel.figure)
    assert isinstance(one.ax, Axes)
    one.figure.canvas.draw()
    for ax in panel.ax:  # none gets smaller than the plot is alone
        assert (_size(ax) >= 0.95 * _size(one.ax)).all()


def test_a_legend_of_a_figure_folds_to_its_plot_in_a_panel() -> None:
    def draw(ax: Axes) -> None:
        for i in range(4):
            ax.plot([0, 1], [i, i], label=f"a branch of a long name {i}")
        ax.figure.legend(loc="outside upper center", ncols=4)

    one = bp.panel(draw).plots[0].legend(loc="outside lower center")
    panel = one | one
    figure = panel.figure
    figure.canvas.draw()
    for legend in figure.findobj(Legend):
        assert legend.get_window_extent().width <= figure.bbox.width / 2


def test_a_second_wide_legend_of_your_own_does_not_move_for_ever() -> None:
    def draw(ax: Axes) -> None:
        first = ax.legend(handles=[Patch(label="x")], loc=(1, 0.8))
        ax.add_artist(first)
        ax.legend(handles=[Patch(label="a long name " * 4)], loc=(1, 0))

    assert bp.panel(draw).plots[0].figure.legends
