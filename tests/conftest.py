"""Shared test setup: draw without a display and close every figure."""

from collections.abc import Iterator

import bixverse as bv
import matplotlib
import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from bixverse import params

matplotlib.use("Agg")

import matplotlib.pyplot as plt


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


@pytest.fixture
def nature() -> Iterator[None]:
    with plt.style.context("bixverse_plots.nature"):
        yield


N = 480


@pytest.fixture(scope="session")
def sc(tmp_path_factory):
    """Three cell types with a marker each, four samples per condition.

    T cells are three times as frequent in stim, so Milo has hits. There is no
    DC, though `LINEAGES` names it.
    """
    rng = np.random.default_rng(0)
    condition = np.repeat(["ctrl", "stim"], N // 2)
    sample = np.char.add(condition, np.tile(["1", "2", "3", "4"], N // 4))
    share = np.where(condition == "stim", 0.6, 0.2)
    kind = np.where(rng.random(N) < share, "T", rng.choice(["B", "Mono"], N))
    rate = np.full((N, 60), 1.0)
    for i, name in enumerate(["T", "B", "Mono"]):
        rate[np.ix_(kind == name, range(20 * i, 20 * i + 20))] = 5
    sc = bv.io.load_csr(
        tmp_path_factory.mktemp("look") / "sc",
        sp.csr_matrix(rng.poisson(rate).astype(np.uint32)),
        pl.DataFrame(
            {
                "cell_id": [f"c{i}" for i in range(N)],
                "cell_type": kind,
                "condition": condition,
                "sample": sample,
            }
        ),
        pl.DataFrame({"gene_id": [f"g{i}" for i in range(60)]}),
        qc=params.MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
        verbose=0,
    )
    bv.pp.find_hvg(sc, hvg_no=60, verbose=0)
    bv.pp.calculate_pca(sc, 5, verbose=0)
    bv.graph.find_neighbours(sc, verbose=0)
    return sc


@pytest.fixture(scope="session")
def milo(sc):
    design = sc.obs().select("sample", "condition").unique().sort("sample")
    res = bv.de.get_milor_abundances(sc, "sample", verbose=0)
    assert res is not None
    res = bv.de.test_nhoods(res, "~ condition", design, sample_col="sample")
    return bv.de.add_nhoods_info(res, sc.obs(filtered=True)["cell_type"])
