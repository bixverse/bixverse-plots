from itertools import pairwise

import polars as pl
import pytest
from matplotlib.colors import same_color
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from bixverse_plots.look import DOWN, UP
from bixverse_plots.pl import bar_plot

pytestmark = pytest.mark.usefixtures("nature")


@pytest.fixture
def scores() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "source": ["MYC", "STAT1", "IRF9", "E2F1", "SPI1"],
            "es": [-3.0, 12.0, 8.0, -5.0, 1.0],
            "fdr": [0.01, 0.001, 0.01, 0.2, 0.9],
        }
    )


def _bars(ax) -> list[Rectangle]:
    return [p for p in ax.patches if isinstance(p, Rectangle)]


def _names(ax) -> list[str]:
    return [t.get_text() for t in ax.get_yticklabels()]


def _said(plot) -> str:
    return "\n".join(t.get_text() for t in plot.figure.findobj(Text))


def test_highest_on_top_up_is_red_and_down_is_blue(scores) -> None:
    ax = bar_plot(scores).ax
    assert _names(ax) == ["STAT1", "IRF9", "SPI1", "MYC", "E2F1"]
    assert ax.yaxis_inverted()
    assert [b.get_width() for b in _bars(ax)] == [12, 8, 1, -3, -5]
    colours = [b.get_facecolor() for b in _bars(ax)]
    assert all(same_color(c, UP) for c in colours[:3])
    assert all(same_color(c, DOWN) for c in colours[3:])


def test_the_strongest_each_way(scores) -> None:
    assert _names(bar_plot(scores, n_terms=1).ax) == ["STAT1", "E2F1"]


def test_only_significant_ones_unless_asked_for_by_name(scores) -> None:
    ax = bar_plot(scores, fdr="fdr").ax
    assert _names(ax) == ["STAT1", "IRF9", "MYC"]
    asked = bar_plot(scores, ["SPI1", "STAT1"], fdr="fdr")
    assert _names(asked.ax) == ["STAT1", "SPI1"]
    strong, weak = (b.get_facecolor() for b in _bars(asked.ax))
    assert same_color(strong, UP) and not same_color(weak, UP)
    assert "0.05" in _said(asked)
    with pytest.raises(ValueError, match="below"):
        _ = bar_plot(scores, fdr="fdr", fdr_threshold=1e-9).ax


def test_a_score_of_zero_is_neither_up_nor_down(scores) -> None:
    flat = scores.with_columns(es=pl.col("es").clip(0))
    assert _names(bar_plot(flat).ax) == ["STAT1", "IRF9", "SPI1"]
    with pytest.raises(ValueError, match="zero"):
        _ = bar_plot(scores.with_columns(es=pl.lit(0.0))).ax


def test_a_name_never_breaks_inside_a_word() -> None:
    name = "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION"
    ax = bar_plot(pl.DataFrame({"source": [name], "es": [2.0]})).ax
    assert _names(ax) == [name]


def test_the_label_of_the_axis(scores) -> None:
    assert bar_plot(scores).ax.get_xlabel() == "Score"
    ax = bar_plot(scores, x_label="activity score").ax
    assert ax.get_xlabel() == "activity score"


def test_long_names_stay_on_the_page() -> None:
    name = "Regulation of insulin-like growth factor transport and uptake by binding"
    plot = bar_plot(pl.DataFrame({"source": [name], "es": [2.0]}))
    plot.figure.canvas.draw()
    (label,) = plot.ax.get_yticklabels()
    assert label.get_window_extent().x0 >= 0
    assert "\n" in label.get_text()


@pytest.mark.parametrize(
    ("change", "kwargs", "match"),
    [
        ({}, {"terms": "NOPE"}, "NOPE"),
        ({}, {"terms": []}, "empty"),
        ({}, {"n_terms": 0}, "n_terms"),
        ({}, {"score": "nes"}, "nes"),
        ({"es": pl.lit(float("inf"))}, {}, "infinite"),
        ({"source": pl.lit("A")}, {}, "more than one"),
        ({"es": pl.lit(None, pl.Float64)}, {}, "No "),
    ],
)
def test_bar_refuses(scores, change, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        _ = bar_plot(scores.with_columns(**change), **kwargs).ax


def test_names_of_many_lines_do_not_run_into_each_other() -> None:
    long = "regulation of the response to interferon gamma signalling in myeloid cells"
    names = [f"{long} number {i}" for i in range(8)]
    ax = bar_plot(pl.DataFrame({"source": names, "es": range(1, 9)})).ax
    ax.figure.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.get_yticklabels()]
    assert not any(a.overlaps(b) for a, b in pairwise(boxes))


def test_a_very_long_name_joined_by_underscores_wraps_there() -> None:
    name = "GOBP_ANTIGEN_PROCESSING_AND_PRESENTATION_OF_EXOGENOUS_PEPTIDE_ANTIGEN"
    ax = bar_plot(pl.DataFrame({"source": [name], "es": [1.0]})).ax
    shown = _names(ax)[0]
    assert max(map(len, shown.split("\n"))) <= 38
    assert shown.replace("\n", "") == name
