import warnings

import bixverse as bv
import numpy as np
import polars as pl
import pytest
from matplotlib.colors import to_rgb

from bixverse_plots.pl import nmf_usage_plot

pytestmark = pytest.mark.usefixtures("nature")

RED, BLUE = to_rgb("#ff0000"), to_rgb("#0000ff")


@pytest.fixture
def tables() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Four B cells that use the first programme and two T cells of the second."""
    usage = pl.DataFrame(
        {
            "comp_01": [1.0, 3.0, 2.0, 4.0, 1e-10, 1e-10],
            "comp_02": [3.0, 1.0, 2.0, 1e-10, 5.0, 1e-10],
            "cell_idx": range(6),
        }
    )
    obs = pl.DataFrame({"cell_idx": range(6), "kind": ["B"] * 4 + ["T"] * 2})
    return obs, usage


def test_every_cell_is_filled_with_its_programmes(tables) -> None:
    colours = {"comp_01": "#ff0000", "comp_02": "#0000ff"}
    ax = nmf_usage_plot(*tables, "kind", colours=colours).ax
    b, t = (np.asarray(i.get_array()) for i in ax.images)
    first = (b == RED).all(axis=2).mean(axis=0)
    assert first == pytest.approx([1, 0.75, 0.5, 0.25], abs=0.01)  # most first
    assert ((b == RED) | (b == BLUE))[..., [0, 2]].all()
    assert (t[:, 0] == BLUE).all()
    assert (t[:, 1] == 1).all()  # a cell without usage is left white
    assert [x.get_text() for x in ax.get_xticklabels()] == ["B", "T"]
    names = [x.get_text() for x in ax.get_legend().get_texts()]
    assert names == ["Programme 2", "Programme 1"]
    assert not ax.texts


def test_meta_cells_are_matched_by_their_own_index(tables) -> None:
    obs, usage = (t.rename({"cell_idx": "meta_cell_idx"}) for t in tables)
    ax = nmf_usage_plot(obs, usage, "kind").ax
    assert [x.get_text() for x in ax.get_xticklabels()] == ["B", "T"]
    assert len(ax.get_legend().get_texts()) == 2  # the index is no programme


def test_the_usage_goes_second(tables) -> None:
    obs, usage = tables
    with pytest.raises(ValueError, match="kind"):  # both are plain tables
        _ = nmf_usage_plot(usage, obs, "kind").ax


def test_the_draw_is_capped_and_said(tables) -> None:
    ax = nmf_usage_plot(*tables, "kind", max_cells_per_group=2).ax
    assert [np.asarray(i.get_array()).shape[1] for i in ax.images] == [2, 2]
    assert "Up to 2 random cells per group" in ax.texts[0].get_text()


def test_usage_of_a_result_and_bad_input(sc, tables) -> None:
    res = bv.nmf.consensus_nmf(sc, k=3, n_runs=3, verbose=0)
    lineages = {"Lymphoid": ["T", "B"], "Myeloid": ["Mono"]}
    ax = nmf_usage_plot(sc, res, "cell_type", lineages=lineages).ax
    assert [x.get_text() for x in ax.get_xticklabels()] == ["T", "B", "Mono"]
    obs, usage = tables
    with pytest.raises(ValueError, match="cell_idx"):
        nmf_usage_plot(obs, usage.drop("cell_idx"), "kind").ax
    with pytest.raises(ValueError, match="nope"):
        nmf_usage_plot(obs, usage, "nope").ax
    with pytest.raises(ValueError, match="No cell"):
        nmf_usage_plot(obs.with_columns(pl.col("cell_idx") + 100), usage, "kind").ax


def test_twenty_programmes_all_stand_in_the_key() -> None:
    usage = pl.DataFrame({f"comp_{i:02}": [1.0, 2.0] for i in range(1, 21)})
    usage = usage.with_columns(cell_idx=pl.Series([0, 1]))
    obs = pl.DataFrame({"cell_idx": [0, 1], "kind": ["B", "T"]})
    ax = nmf_usage_plot(obs, usage, "kind").ax
    ax.figure.canvas.draw()
    box, page = ax.get_legend().get_window_extent(), ax.figure.bbox
    assert box.y0 >= page.y0
    assert box.y1 <= page.y1


@pytest.mark.parametrize("n", [12, 20])
def test_long_names_of_types_and_programmes_stay_on_the_page(n: int) -> None:
    usage = pl.DataFrame({f"comp_{i:02}": [1.0] * n for i in range(1, n + 1)})
    usage = usage.with_columns(cell_idx=pl.int_range(n))
    kinds = [f"Tissue resident memory T cell {i}" for i in range(n)]
    obs = pl.DataFrame({"cell_idx": range(n), "kind": kinds})
    titles = {f"comp_{i:02}": f"Response to interferon {i}" for i in range(1, n + 1)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a layout that collapses only warns
        ax = nmf_usage_plot(obs, usage, "kind", titles=titles).ax
        ax.figure.canvas.draw()
    page = ax.figure.bbox
    key = ax.get_legend().get_window_extent()
    boxes = [t.get_window_extent() for t in ax.get_xticklabels()] + [key]
    assert min(b.y0 for b in boxes) >= page.y0
    assert key.y1 <= page.y1
    assert max(b.x1 for b in boxes) <= page.x1
    assert ax.get_window_extent().width > 3.5 * ax.figure.dpi


def test_names_stand_upright_when_the_narrowest_block_has_no_room() -> None:
    kinds = [str(k) for k in range(10, 18) for _ in range(500)]
    kinds += [str(k) for k in range(18, 26) for _ in range(10)]
    usage = pl.DataFrame({"comp_01": 1.0, "cell_idx": range(len(kinds))})
    obs = pl.DataFrame({"cell_idx": range(len(kinds)), "kind": kinds})
    ax = nmf_usage_plot(obs, usage, "kind").ax
    assert {t.get_rotation() for t in ax.get_xticklabels()} == {90}


def test_a_single_cell_can_still_be_seen() -> None:
    usage = pl.DataFrame({"comp_01": 1.0, "cell_idx": range(101)})
    obs = pl.DataFrame({"cell_idx": range(101), "kind": ["B"] * 100 + ["T"]})
    ax = nmf_usage_plot(obs, usage, "kind").ax
    b, t = (np.ptp(i.get_extent()[:2]) for i in ax.images)
    assert t == pytest.approx(0.04 * b)


def test_usage_wants_at_least_one_cell_per_type(tables) -> None:
    with pytest.raises(ValueError, match="max_cells_per_group"):
        nmf_usage_plot(*tables, "kind", max_cells_per_group=0).ax


def test_upright_names_do_not_squeeze_the_bars() -> None:
    usage = pl.DataFrame({"comp_01": 1.0, "cell_idx": range(800)})
    high = []
    for name in ("T", "Megakaryocyte"):
        kinds = [f"{name} {i % 8}" for i in range(800)]
        obs = pl.DataFrame({"cell_idx": range(800), "kind": kinds})
        ax = nmf_usage_plot(obs, usage, "kind").ax
        ax.figure.canvas.draw()
        high.append(ax.get_window_extent().height / ax.figure.dpi)
    assert high[1] == pytest.approx(high[0], abs=0.15)


def test_the_key_moved_below_lists_the_first_programme_first() -> None:
    usage = pl.DataFrame({"comp_01": 2.0, "comp_02": 1.0, "cell_idx": range(40)})
    obs = pl.DataFrame({"cell_idx": range(40), "kind": ["a", "b"] * 20})
    plot = nmf_usage_plot(obs, usage, "kind")
    below = plot.legend(loc="outside lower center")
    (key,) = below.figure.legends
    names = [t.get_text() for t in key.get_texts()]
    assert names == sorted(names)
