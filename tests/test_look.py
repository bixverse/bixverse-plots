import matplotlib.pyplot as plt
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle

from bixverse_plots import lineage_colours, sample_colours
from bixverse_plots.look import DOWN, UP, _levels, _percent, _short, _sides, _width
from bixverse_plots.pl import dot_plot, embedding_plot, violin_plot

pytestmark = pytest.mark.usefixtures("nature")

LINEAGES = {"Lymphoid": ["T", "B"], "Myeloid": ["Mono", "DC"]}
N = 480


def test_a_lineage_is_a_hue_and_a_cell_type_a_shade() -> None:
    colours = lineage_colours(LINEAGES)
    assert list(colours) == ["T", "B", "Mono", "DC"]
    assert len(set(colours.values())) == 4
    many = lineage_colours({"one": [str(i) for i in range(9)]})
    assert len(set(many.values())) == 9
    with pytest.raises(ValueError, match="two lineages"):
        lineage_colours({"a": ["T"], "b": ["T"]})
    with pytest.raises(ValueError, match="At most"):
        lineage_colours({str(i): [str(i)] for i in range(7)})


def test_samples_keep_their_order_and_colour_from_plot_to_plot() -> None:
    names = ["10 ctrl", "9 stim", "9 ctrl", "101 ctrl"]
    ordered = ["9 ctrl", "9 stim", "10 ctrl", "101 ctrl"]
    obs = pl.DataFrame(
        {
            "sample": names * 20,
            "nnz": range(100, 180),
            "dim_1": range(80),
            "dim_2": range(80),
        }
    )
    colours = sample_colours(obs["sample"])
    assert list(colours) == ordered
    violin = violin_plot(obs, "sample", "nnz").ax[0]
    assert [t.get_text() for t in violin.get_xticklabels()] == ordered
    fills = [to_hex(c.get_facecolor()[0]) for c in violin.collections if c.get_alpha()]
    assert fills == list(colours.values())
    legend = embedding_plot(obs, "umap", "sample", colours=colours).ax.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [f"{n} (20)" for n in ordered]
    assert [to_hex(p.get_facecolor()) for p in legend.get_patches()] == fills


def test_an_enum_of_samples_keeps_its_own_order() -> None:
    column = pl.Series(["a", "b"], dtype=pl.Enum(["b", "a"]))
    assert list(sample_colours(column)) == ["b", "a"]


def test_dot_plot_rows_follow_the_lineages() -> None:
    dots = pl.DataFrame(
        {
            "gene": ["g"] * 3,
            "group": ["B", "Mono", "T"],
            "mean_exp": [1.0, 2.0, 3.0],
            "pct_exp": [10.0, 20.0, 30.0],
            "scaled_exp": [0.1, 0.2, 0.3],
        }
    )
    ax = dot_plot(dots, lineages=LINEAGES).ax
    assert _names(ax) == ["T", "B", "Mono"]
    colours = lineage_colours(LINEAGES)
    assert _rail(ax) == [colours[t] for t in ("T", "B", "Mono")]


def _rail(ax: Axes) -> list[str]:
    """The colour strip, top to bottom."""
    strip = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_width() == 3]
    return [to_hex(p.get_facecolor()) for p in sorted(strip, key=lambda p: p.get_y())]


def _names(ax: Axes) -> list[str]:
    ticks = zip(ax.get_yticks(), ax.get_yticklabels(), strict=True)
    return [t.get_text() for _, t in sorted(ticks, key=lambda k: float(k[0]))]


def test_the_widest_text_is_measured_in_inches() -> None:
    assert _width(["a", "a long name"]) == _width(["a long name"])
    assert 0.3 < _width(["a long name"]) < 1.0


def test_a_share_never_rounds_to_none_or_all() -> None:
    shares = (0, 0.004, 0.5, 0.994, 0.996, 1)
    said = ["0%", "<1%", "50%", ">99%", ">99%", "100%"]
    assert [_percent(s) for s in shares] == said


def _axis(width: float, groups: tuple[str, str]) -> Axes:
    _, ax = plt.subplots(figsize=(width, 2))
    ax.set_xlabel("log$_2$ fold change")
    _sides(ax, groups)
    ax.figure.canvas.draw()
    return ax


def _overlaps(ax: Axes) -> bool:
    title = ax.xaxis.label.get_window_extent()
    left, right = (t.get_window_extent() for t in ax.texts)
    return left.x1 > title.x0 or right.x0 < title.x1


def test_each_side_of_zero_names_its_group_in_its_colour() -> None:
    ax = _axis(3.5, ("ctrl", "stim"))
    said = [t.get_text() for t in ax.texts]
    assert said == ["\u2190 Higher in ctrl", "Higher in stim \u2192"]
    assert [to_hex(t.get_color()) for t in ax.texts] == [DOWN, UP]
    assert not _overlaps(ax)


@pytest.mark.parametrize(
    ("width", "said"),
    [
        (4.5, "\u2190 Higher in {}"),
        (3.4, "Higher in {}"),
    ],
)
def test_long_group_names_stay_clear_of_the_axis_title(width, said) -> None:
    name = "interferon treatment"  # 20 characters
    ax = _axis(width, (name, name))
    assert ax.texts[0].get_text() == said.format(name)
    assert not _overlaps(ax)


@pytest.mark.parametrize("width", [2.4, 3.0, 3.5])
def test_group_names_too_long_for_a_side_go_under_the_axis_title(width) -> None:
    ax = _axis(width, ("untreated control", "interferon beta stimulated monocytes"))
    label = ax.xaxis.label
    title = label.get_window_extent()  # with the room it makes for them
    left, right = (t.get_window_extent() for t in ax.texts)
    assert left.x1 < right.x0
    words = plt.figure().text(0, 0, "log$_2$ fold change", size=label.get_fontsize())
    assert max(left.y1, right.y1) <= title.y1 - words.get_window_extent().height
    assert min(left.y0, right.y0) >= title.y0 - 1  # a note comes after the title


def test_legend_titles_are_as_large_as_the_entries() -> None:
    _, ax = plt.subplots()
    ax.plot([0, 1], label="x")
    legend = ax.legend(title="key")
    assert legend.get_title().get_fontsize() == legend.get_texts()[0].get_fontsize()


def test_sorted_names_keep_their_colour_whoever_sorted_them() -> None:
    # bixverse makes an Enum in plain order, where CD14 is before CD4
    names, ordered = ["CD4 T", "B", "CD14 mono"], ["B", "CD4 T", "CD14 mono"]
    assert _levels(pl.Series(names)) == ordered
    assert _levels(pl.Series(names, dtype=pl.Enum(sorted(names)))) == ordered
    own = ["CD14 mono", "B", "CD4 T"]
    assert _levels(pl.Series(names, dtype=pl.Enum(own))) == own
    assert _levels(pl.Series([10, 2, 1])) == ["1", "2", "10"]
    assert _levels(pl.Series([-1, 0, 1])) == ["-1", "0", "1"]


def test_a_short_number_has_no_power_of_ten() -> None:
    said = [_short(v) for v in (0, 0.04, 2.45, 99.7, 1234, -120.4)]
    assert said == ["0", "0.04", "2.5", "100", "1,234", "\N{MINUS SIGN}120"]
