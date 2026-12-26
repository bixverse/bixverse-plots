"""Variable genes, as bixverse chose them."""

import bixverse as bv
import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from bixverse import params

from bixverse_plots.pl import hvg_plot

pytestmark = pytest.mark.usefixtures("nature")


@pytest.fixture(scope="module")
def chosen(tmp_path_factory):
    """Sixty genes, of which g0 to g9 differ between two halves of the cells."""
    rng = np.random.default_rng(0)
    rate = np.full((400, 60), 2.0)
    rate[:200, :10] = 12
    sc = bv.io.load_csr(
        tmp_path_factory.mktemp("hvg") / "sc",
        sp.csr_matrix(rng.poisson(rate).astype(np.uint32)),
        pl.DataFrame({"cell_id": [f"c{i}" for i in range(400)]}),
        pl.DataFrame({"gene_id": [f"g{i}" for i in range(60)]}),
        qc=params.MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
        verbose=0,
    )
    return sc


def _dots(ax) -> dict[str, np.ndarray]:
    return {c.get_gid(): np.asarray(c.get_offsets()) for c in ax.collections}


@pytest.mark.parametrize(
    ("method", "y"),
    [
        ("vst", "var_std"),
        ("meanvarbin", "dispersion_scaled"),
        ("dispersion", "dispersion"),
    ],
)
def test_the_selected_genes_stand_out_and_the_top_ones_are_named(
    chosen, method, y
) -> None:
    bv.pp.find_hvg(
        chosen, hvg_no=12, hvg_params=params.HvgParams(method=method), verbose=0
    )
    ax = hvg_plot(chosen, n_genes=3).ax
    var = chosen.var()
    dots = _dots(ax)
    assert len(dots["selected"]) == 12 and len(dots["others"]) == 48
    mine = var[np.sort(chosen.map.hvg).tolist()]
    assert np.sort(dots["selected"][:, 1]) == pytest.approx(np.sort(mine[y]))
    named = {t.get_text() for t in ax.texts if t.get_fontstyle() == "italic"}
    top = mine.sort(y, descending=True)["gene_id"][:3]
    assert named == set(top)
    assert ax.texts[0].get_text() == "12 of 60 genes selected"
    none = hvg_plot(chosen, n_genes=-1).ax
    assert not [t for t in none.texts if t.get_fontstyle() == "italic"]


def test_without_a_selection_there_is_nothing_to_draw(chosen, monkeypatch) -> None:
    monkeypatch.setattr(chosen.map, "hvg", None)
    with pytest.raises(ValueError, match="find_hvg"):
        hvg_plot(chosen).ax


def test_genes_ranked_by_residuals_have_no_plot(chosen) -> None:
    bv.pp.find_hvg(chosen, hvg_no=12, verbose=0)
    bv.pp.fit_residuals(chosen, verbose=0)
    method = params.HvgParams(method="residual")
    bv.pp.find_hvg(chosen, hvg_no=12, hvg_params=method, verbose=0)
    with pytest.raises(ValueError, match="residual_variance"):
        hvg_plot(chosen).ax
