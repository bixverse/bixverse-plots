import warnings

import numpy as np
import polars as pl
import pytest
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.colors import same_color
from matplotlib.text import Text

from bixverse_plots import panel
from bixverse_plots.look import DOWN, UP
from bixverse_plots.pl import (
    activity_heatmap_plot,
    activity_target_plot,
    embedding_plot,
    volcano_plot,
)

pytestmark = pytest.mark.usefixtures("nature")


@pytest.fixture
def scores() -> pl.DataFrame:
    """STAT1 up in both, MYC down in both, NAB2 without a score in s10."""
    return pl.DataFrame(
        {
            "obs": ["s2", "s2", "s2", "s10", "s10"],
            "source": ["MYC", "STAT1", "NAB2", "STAT1", "MYC"],
            "es": [-3.0, 12.0, 1.0, 8.0, -5.0],
        }
    )


@pytest.fixture
def targets() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "target": ["ISG15", "KIT", "MYC", "JUN"],
            "z": [90.0, 4.0, -6.0, -2.0],
            "weight": [1.0, -1.0, -1.0, 1.0],
        }
    )


def _tiles(plot) -> QuadMesh:
    meshes = plot.figure.findobj(QuadMesh)
    return next(m for m in meshes if np.ndim(m.get_array()) == 2)


def _texts(plot) -> list[Text]:
    return [t for t in plot.figure.findobj(Text) if t.get_text()]


def _said(plot) -> str:
    return "\n".join(t.get_text() for t in _texts(plot))


def test_the_highest_source_is_on_top_and_a_missing_pair_is_no_zero(scores) -> None:
    plot = activity_heatmap_plot(scores)
    values = np.ma.masked_invalid(np.ma.asarray(_tiles(plot).get_array()))
    assert values.tolist() == [[12, 8], [1, None], [-3, -5]]  # s2 before s10
    assert _tiles(plot).get_clim() == (-12, 12)
    red, _, blue, _ = _tiles(plot).to_rgba(np.array(12))
    assert red > blue
    marks = plot.figure.findobj(PathCollection)
    assert [np.shape(c.get_offsets())[0] for c in marks] == [1]
    assert "Activity score" in _said(plot)
    assert "no score" in _said(plot)


def test_a_full_table_has_no_note_and_names_stand_upright(scores) -> None:
    plot = activity_heatmap_plot(scores, ["MYC", "STAT1"])
    assert "no score" not in _said(plot)
    assert np.asarray(_tiles(plot).get_array()).tolist() == [[-3, -5], [12, 8]]
    name = next(t for t in _texts(plot) if t.get_text() == "STAT1")
    assert name.get_fontstyle() == "normal"


def test_the_strongest_sources_of_either_sign_are_kept(scores) -> None:
    assert "NAB2" not in _said(activity_heatmap_plot(scores, n_sources=2))


def test_any_name_can_be_a_contrast(scores) -> None:
    names = {"s2": "source", "s10": "*"}
    said = _said(
        activity_heatmap_plot(scores.with_columns(pl.col("obs").replace(names)))
    )
    assert "source" in said and "*" in said


def test_a_contrast_without_scores_keeps_its_column(scores) -> None:
    empty = pl.DataFrame({"obs": ["s1"], "source": ["MYC"], "es": [None]})
    plot = activity_heatmap_plot(pl.concat([empty.cast({"es": float}), scores]))
    assert np.shape(_tiles(plot).get_array()) == (3, 3)
    assert "s1" in _said(plot)


def test_bad_scores_are_refused(scores) -> None:
    with pytest.raises(ValueError, match="more than one"):
        activity_heatmap_plot(pl.concat([scores, scores])).figure
    with pytest.raises(ValueError, match="GATA1"):
        activity_heatmap_plot(scores, ["GATA1"]).figure
    with pytest.raises(ValueError, match="Columns not in frame"):
        activity_heatmap_plot(scores.drop("es")).figure
    with pytest.raises(ValueError, match="No scores"):
        activity_heatmap_plot(scores.clear()).figure
    with pytest.raises(ValueError, match="empty"):
        activity_heatmap_plot(scores, []).figure
    with pytest.raises(ValueError, match="n_sources"):
        activity_heatmap_plot(scores, n_sources=0).figure


def test_a_target_counts_by_its_change_times_its_weight(targets) -> None:
    ax = activity_target_plot(targets, n_genes=1).ax
    up, down, off = (
        next(c for c in ax.collections if c.get_gid() == g)
        for g in ("up", "down", "repressed up")
    )
    # MYC is repressed and falls, so it speaks for the source
    assert up.get_offsets()[:, 1].tolist() == [90]
    assert off.get_offsets()[:, 1].tolist() == [6]
    assert down.get_offsets()[:, 1].tolist() == [-2]
    assert same_color(up.get_facecolor()[0], UP)
    assert same_color(down.get_facecolor()[0], DOWN)
    named = [t.get_text() for t in ax.texts if t.get_bbox_patch() is not None]
    assert sorted(named) == ["ISG15", "KIT"]
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == [
        "Supports activity (2)",
        "Against (2)",
        "Repressed target (2)",
    ]
    assert ax.get_ylabel() == "z \N{MULTIPLICATION SIGN} weight"


def test_a_target_that_did_not_change_takes_no_side(targets) -> None:
    ax = activity_target_plot(targets.with_columns(z=0.0)).ax
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend[:2] == ["Supports activity (0)", "Against (0)"]


def test_ranks_are_whole_numbers(targets) -> None:
    many = pl.DataFrame({"target": [f"g{i}" for i in range(139)]})
    many = many.with_columns(z=pl.int_range(139).cast(pl.Float64), weight=1.0)
    for table in (targets.head(1), targets.head(2), targets, many):
        ticks = activity_target_plot(table).ax.get_xticks()
        assert len(ticks)
        assert all(float(t).is_integer() and 1 <= t <= table.height for t in ticks)
    assert activity_target_plot(targets.head(1)).ax.get_xlabel() == "1 target"


def test_targets_of_one_source_only(targets) -> None:
    with pytest.raises(ValueError, match="one source"):
        activity_target_plot(pl.concat([targets, targets])).figure
    with pytest.raises(ValueError, match="No targets"):
        activity_target_plot(targets.clear()).figure
    with pytest.raises(ValueError, match="GATA1"):
        activity_target_plot(targets, highlight="GATA1").figure
    with pytest.raises(ValueError, match="n_genes"):
        activity_target_plot(targets, n_genes=-1).figure


def test_names_at_both_ends_of_many_targets_stay_readable() -> None:
    # as for STAT1: the strongest targets sit almost on one another
    pull = np.tanh(np.linspace(2, -2, 139)) * 8
    genes = pl.DataFrame(
        {"target": [f"GENE{i}" for i in range(139)], "z": pull, "weight": 1.0}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # a line under a box, an overlap
        assert activity_target_plot(genes).figure


@pytest.mark.parametrize("geom", ["raster", "hex"])
def test_a_signed_scale_has_its_middle_at_zero(geom) -> None:
    rng = np.random.default_rng(0)
    cells = pl.DataFrame(
        {
            "dim_1": rng.normal(size=500),
            "dim_2": rng.normal(size=500),
            "STAT1": rng.uniform(-1, 6, 500),
        }
    )
    ax = embedding_plot(cells, "umap", "STAT1", cmap="diverging", geom=geom).ax
    points = ax.collections[0]
    low, high = points.get_clim()
    assert low == -high < 0
    assert same_color(points.to_rgba(np.array(high)), UP)
    assert same_color(points.to_rgba(np.array(low)), DOWN)


def test_scores_are_not_called_genes_or_fold_changes() -> None:
    res = pl.DataFrame(
        {"source": ["STAT1", "MYC"], "es": [12.0, -5.0], "fdr": [1e-9, 1e-4]}
    )
    plot = volcano_plot(res, label_col="source", log_fc="es", kind="activity")
    said = _said(plot)
    assert plot.ax.get_xlabel() == "Activity score"
    assert "2 scores, FDR < 0.05" in said
    assert "Up (1)" in said
    assert "fold" not in said and "FC" not in said and "gene" not in said
    boxed = [t for t in plot.ax.texts if t.get_bbox_patch() is not None]
    assert {t.get_fontstyle() for t in boxed} == {"normal"}


def test_the_key_takes_more_rows_on_a_narrow_plot(targets) -> None:
    plot = activity_target_plot(targets, n_genes=0)
    ax = plot.size(width=2).ax
    key, page = ax.get_legend().get_window_extent(), ax.figure.bbox
    assert page.x0 <= key.x0 and key.x1 <= page.x1
    assert panel(plot, plot, plot).size(width="page").figure  # no "No room"
