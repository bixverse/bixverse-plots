import numpy as np
import polars as pl
import pytest
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_hex
from matplotlib.text import Text

from bixverse_plots.pl import (
    program_heatmap_plot,
    program_plot,
    program_similarity_plot,
)

pytestmark = pytest.mark.usefixtures("nature")


def _tiles(plot) -> list[np.ndarray]:
    """The values of the tiles, block by block."""
    meshes = [m for m in plot.figure.findobj(QuadMesh) if m.get_rasterized()]
    return [np.ma.getdata(m.get_array()) for m in meshes]


def _texts(plot) -> set[str]:
    return {t.get_text() for a in plot.figure.axes for t in a.texts}


@pytest.fixture
def weights() -> pl.DataFrame:
    """Two programmes, each found in three samples, over 40 genes."""
    rng = np.random.default_rng(0)
    table = rng.uniform(0, 0.1, (40, 6))
    table[:5, [0, 2, 4]] += np.arange(6, 1, -1)[:, None]
    table[5:10, [1, 3, 5]] += np.arange(6, 1, -1)[:, None]
    names = [f"s{i}_{j}" for i in range(3) for j in "ab"]
    genes = pl.Series("gene_id", [f"g{i}" for i in range(40)])
    return pl.DataFrame({n: table[:, i] for i, n in enumerate(names)}).insert_column(
        0, genes
    )


def test_programmes_that_share_their_genes_are_one_block(weights) -> None:
    plot = program_similarity_plot(weights, 2, n_genes=5)
    assert sorted(round(float(t.mean()), 6) for t in _tiles(plot)) == [0, 0, 1, 1]
    assert {"MP1", "MP2", "g0, g1, g2", "g5, g6, g7"} <= _texts(plot)


def test_the_colour_is_the_share_of_top_genes_in_common(weights) -> None:
    n = 12
    a, b = (
        set(weights.sort(c, descending=True)["gene_id"][:n]) for c in ("s0_a", "s1_a")
    )
    two = weights.select("gene_id", "s0_a", "s1_a")
    (tiles,) = _tiles(program_similarity_plot(two, 1, n_genes=n))
    known = len(a & b) / len(a | b)
    assert np.sort(tiles.ravel()) == pytest.approx([known, known, 1, 1])


def test_your_own_blocks_and_a_strip(weights) -> None:
    names = weights.columns[1:]
    kinds = {n: "first" if n.endswith("a") else "second" for n in names}
    of = {n: n[:2] for n in names}
    plot = program_similarity_plot(
        weights, kinds, n_genes=5, annotation=of, annotation_title="sample"
    )
    assert {"first", "second"} <= _texts(plot)
    with pytest.raises(ValueError, match="s0_a"):
        program_similarity_plot(weights, {"s0_b": "x"}, n_genes=5).ax
    with pytest.raises(ValueError, match="s2_b"):
        program_similarity_plot(
            weights, 2, n_genes=5, annotation=dict.fromkeys(names[:5], "x")
        ).ax
    with pytest.raises(ValueError, match="from 1 to 6"):
        program_similarity_plot(weights, 7, n_genes=5).ax
    with pytest.raises(ValueError, match="n_genes"):
        program_similarity_plot(weights, 2, n_genes=41).ax


def test_every_top_gene_stands_once_under_the_programme_that_weighs_it_most() -> None:
    weights = pl.DataFrame(
        {
            "gene_id": ["a", "b", "both", "none"],
            "comp_01": [4.0, 0.0, 3.0, 0.1],
            "comp_02": [0.0, 2.0, 1.5, 0.0],
        }
    )
    plot = program_heatmap_plot(weights, n_genes=2)
    first, second = sorted(_tiles(plot), key=lambda t: -t.shape[1])
    # a and both, then b; each gene over its highest weight
    assert first == pytest.approx(np.array([[1, 1], [0, 0.5]]))
    assert second == pytest.approx(np.array([[0], [1]]))
    shown = {t.get_text() for t in plot.figure.findobj(Text)}
    assert {"Programme 1", "Programme 2", "a", "b", "both"} <= shown
    assert "none" not in shown


def test_a_strip_beside_the_names_says_which_colour_is_which_programme(
    weights,
) -> None:
    colours = {"s0_a": "#ff0000", "s0_b": "#0000ff"}
    two = weights.select("gene_id", "s0_a", "s0_b")
    plot = program_heatmap_plot(two, n_genes=3, colours=colours)
    strips = [m for m in plot.figure.findobj(QuadMesh) if not m.get_rasterized()]
    (beside,) = (m for m in strips if np.shape(m.get_array())[:2] == (2, 1))
    beside.update_scalarmappable()
    assert [to_hex(c) for c in np.asarray(beside.get_facecolor())] == [
        "#ff0000",
        "#0000ff",
    ]


def test_weights_that_cannot_be_drawn(weights) -> None:
    for plot in (program_heatmap_plot, lambda w: program_similarity_plot(w, 2)):
        with pytest.raises(ValueError, match="gene_id"):
            plot(weights.drop("gene_id")).ax
        with pytest.raises(ValueError, match="infinite"):
            plot(weights.with_columns(s0_a=np.inf)).ax


def test_a_hundred_programmes_fit_a_page() -> None:
    rng = np.random.default_rng(0)
    table = {f"p{i}": rng.random(60) for i in range(100)}
    weights = pl.DataFrame({"gene_id": [f"g{i}" for i in range(60)], **table})
    plot = program_similarity_plot(weights, 12)
    assert max(plot.figure.get_size_inches()) <= 7.2
    plot.figure.canvas.draw()
    names = [
        t.get_window_extent()
        for a in plot.figure.axes
        for t in a.texts
        if t.get_text().startswith("MP")
    ]
    assert not any(a.overlaps(b) for i, a in enumerate(names) for b in names[:i])


def _noise(programmes: int, genes: int = 60) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    table = {f"p{i}": rng.random(genes) for i in range(programmes)}
    return pl.DataFrame({"gene_id": [f"g{i}" for i in range(genes)], **table})


@pytest.mark.parametrize("blocks", [16, 30])
def test_every_block_has_its_name_on_the_figure(blocks: int) -> None:
    of = {f"p{i}": f"MP{i % blocks + 1}" for i in range(32)}
    plot = program_similarity_plot(_noise(32), of)
    figure = plot.figure
    figure.canvas.draw()
    inside = {
        t.get_text()
        for a in figure.axes
        for t in a.texts
        if figure.bbox.y0 <= t.get_window_extent().y0
        and t.get_window_extent().y1 <= figure.bbox.y1
    }
    assert {f"MP{i}" for i in range(1, blocks + 1)} <= inside


def test_gene_names_of_many_programmes_do_not_touch() -> None:
    plot = program_heatmap_plot(_noise(20, 2000))
    plot.figure.canvas.draw()
    genes = [
        t.get_window_extent()
        for t in plot.figure.findobj(Text)
        if t.get_visible() and t.get_text().startswith("g")
    ]
    assert len(genes) > 100
    assert not any(a.overlaps(b) for i, a in enumerate(genes) for b in genes[:i])


def _strips(plot, colour: str) -> int:
    """The strips of block colours that hold `colour`."""
    plot.figure.canvas.draw()
    meshes = [m for m in plot.figure.findobj(QuadMesh) if not m.get_rasterized()]
    return sum(
        any(to_hex(c) == colour for c in m.get_facecolor().reshape(-1, 4))
        for m in meshes
    )


def test_the_key_names_the_jaccard_index(weights) -> None:
    plot = program_similarity_plot(weights, 2, n_genes=5)
    shown = {t.get_text() for t in plot.figure.findobj(Text)}
    assert "Jaccard, top\n5 genes" in shown


def test_block_colours_stay_on_top_only_without_another_strip(weights) -> None:
    names = dict.fromkeys(weights.columns[1:], "x")
    red = {"MP1": "#ff0000", "MP2": "#00ff00"}

    def strips(**kwargs) -> int:
        plot = program_similarity_plot(weights, 2, n_genes=5, colours=red, **kwargs)
        return _strips(plot, "#ff0000")

    assert strips() == 2  # top and left
    assert strips(annotation=names) == 1
    assert strips(samples=names) == 1


@pytest.mark.parametrize("n_labels", [3, 0])
def test_every_block_says_in_how_many_samples_it_was_found(
    weights, n_labels: int
) -> None:
    of = dict.fromkeys(weights.columns[1:], "z")
    of |= {"s0_a": "x", "s1_a": "x", "s2_a": "y"}
    plot = program_similarity_plot(weights, 2, n_genes=5, samples=of, n_labels=n_labels)
    figure = plot.figure
    figure.canvas.draw()
    counts = {
        t.get_text(): t
        for a in figure.axes
        for t in a.texts
        if t.get_text().endswith("samples")
    }
    assert set(counts) == {"2/3 samples", "1/3 samples"}
    for text in counts.values():
        assert text.get_window_extent().x1 <= figure.bbox.x1


def test_every_programme_needs_a_sample(weights) -> None:
    of = dict.fromkeys(weights.columns[1:-1], "x")
    with pytest.raises(ValueError, match="s2_b"):
        program_similarity_plot(weights, 2, n_genes=5, samples=of).ax


def test_the_silhouette_stands_under_every_title(weights) -> None:
    two = weights.select("gene_id", "s0_a", "s0_b")
    plain = program_plot(two, n_genes=3).ax
    axes = program_plot(two, n_genes=3, silhouette={"s0_a": 0.999, "s0_b": 0.6249}).ax
    assert [t.get_text() for a in axes for t in a.texts] == [
        "Silhouette 1.00",
        "Silhouette 0.62",
    ]
    assert not [t for a in plain for t in a.texts]
    figure = axes[0].figure
    figure.canvas.draw()
    for ax in axes:
        title = ax.title.get_window_extent()
        assert not title.overlaps(ax.texts[0].get_window_extent())
    taller = figure.get_size_inches()[1] - plain[0].figure.get_size_inches()[1]
    assert taller == pytest.approx(0.1)
    with pytest.raises(ValueError, match="s0_b"):
        program_plot(two, silhouette={"s0_a": 1.0}).ax


def _apart_programmes(each: int) -> pl.DataFrame:
    """Programmes of ten genes each that share none."""
    table = np.full((10 * each, each), 1e-10)
    for i in range(each):
        table[10 * i : 10 * i + 10, i] = 1
    genes = pl.Series("gene_id", [f"g{i}" for i in range(10 * each)])
    frame = pl.DataFrame({f"p{i}": table[:, i] for i in range(each)})
    return frame.insert_column(0, genes)


def test_as_many_blocks_as_asked_where_merges_are_tied() -> None:
    plot = program_similarity_plot(_apart_programmes(6), 3, n_genes=10)
    assert {"MP1", "MP2", "MP3"} <= _texts(plot)


def test_genes_a_sparse_programme_lacks_are_not_shared() -> None:
    (tiles,) = _tiles(program_similarity_plot(_apart_programmes(3), 1, n_genes=20))
    assert tiles == pytest.approx(np.eye(3))


def test_two_programmes_may_have_one_title() -> None:
    titles = {"p0": "Ribosomal", "p1": "Ribosomal"}
    plot = program_heatmap_plot(_apart_programmes(3), n_genes=5, titles=titles)
    assert _tiles(plot)


def test_numbered_gene_ids_are_no_programme(weights) -> None:
    numbered = weights.with_columns(gene_id=pl.int_range(100, 100 + weights.height))
    plot = program_similarity_plot(numbered, 2, n_genes=5)
    assert _tiles(plot)[0].shape[0] == 3  # six programmes in two blocks, not seven
    assert {"100, 101, 102", "105, 106, 107"} <= _texts(plot)
