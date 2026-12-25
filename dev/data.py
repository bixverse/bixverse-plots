"""Public data for the figures, computed with bixverse once and kept in .data."""

import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace

import bixverse as bv
import bixverse.atac
import bixverse.embed
import bixverse.metacells
import bixverse.params
import bixverse.pathways
import numpy as np
import polars as pl
from scipy.stats import norm

CACHE = Path(__file__).parents[1] / ".data"  # not .cache, which zensical empties
LINEAGES = {
    "T and NK": ["CD4 T", "CD8 T", "NK"],
    "B": ["B cell"],
    "Myeloid": ["CD14 mono", "CD16 mono", "DC"],
    "Megakaryocyte": ["Megakaryocyte"],
}
SHORT = {
    "CD4 T cells": "CD4 T",
    "CD8 T cells": "CD8 T",
    "NK cells": "NK",
    "B cells": "B cell",
    "CD14+ Monocytes": "CD14 mono",
    "FCGR3A+ Monocytes": "CD16 mono",
    "Dendritic cells": "DC",
    "Megakaryocytes": "Megakaryocyte",
}
NO_QC = bv.params.MinQualityParams(min_unique_genes=0, min_lib_size=0)


def kang() -> SimpleNamespace:
    """PBMCs of eight donors, control and IFN-beta (Kang et al. 2018).

    `sc` has cell_type, condition, donor, sample, leiden, a UMAP and PCA. The
    rest are results: milo, paga, nmf, qc (by sample), and res and log_cpm (stim
    against ctrl in CD14 monocytes, by donor).
    """
    store, results = CACHE / "kang", CACHE / "kang.pkl"
    if results.exists():
        sc = bv.io.load_existing(store)
        return SimpleNamespace(sc=sc, **pickle.loads(results.read_bytes()))
    CACHE.mkdir(parents=True, exist_ok=True)
    sc = bv.io.load_h5ad(store, bv.io.download_kang_pbmc(), qc=NO_QC, verbose=0)
    obs = sc.obs()
    sc.add_obs(
        pl.DataFrame(
            {
                "cell_type": obs["cell"].cast(pl.String).replace(SHORT),
                "condition": obs["stim"].cast(pl.String),
                "donor": obs["ind"].cast(pl.Int64).cast(pl.String),
                "sample": obs["ind"].cast(pl.Int64).cast(pl.String)
                + " "
                + obs["stim"].cast(pl.String),
            }
        )
    )
    known = (obs["multiplets"].cast(pl.String) == "singlet") & obs["cell"].is_not_null()
    sc.set_cells_to_keep(np.flatnonzero(known.to_numpy()))
    bv.pp.find_hvg(sc, hvg_no=2000, verbose=0)
    bv.pp.calculate_pca(sc, 30, verbose=0)
    bv.integrate.harmony(sc, "condition", additional_batch_columns=["donor"], verbose=0)
    bv.graph.find_neighbours(sc, embd_to_use="harmony", verbose=0)
    bv.graph.find_clusters(sc, res=0.5, name="leiden")
    bv.embed.umap(sc)
    obs = sc.obs(filtered=True)

    design = obs.select("sample", "condition", "donor").unique().sort("sample")
    milo = bv.de.get_milor_abundances(sc, "sample", embd_to_use="harmony", verbose=0)
    assert milo is not None
    milo = bv.de.test_nhoods(
        milo, "~ donor + condition", design, sample_col="sample", coef="conditionstim"
    )
    counts = obs.select("lib_size", "nnz").to_numpy()
    qc = bv.qc.run_cell_qc(
        {"log10_lib_size": np.log10(counts[:, 0]), "log10_nnz": np.log10(counts[:, 1])},
        obs["cell_idx"].to_numpy(),
        groups=obs["sample"].to_list(),
        threshold=3.0,
    )

    res, log_cpm = _stim_against_ctrl(sc, "CD14 mono")
    out = {
        "milo": bv.de.add_nhoods_info(milo, obs["cell_type"]),
        "paga": bv.traj.run_paga(sc, "cell_type", verbose=0),
        "nmf": bv.nmf.consensus_nmf(sc, k=6, n_runs=10, verbose=0),
        "qc": qc,
        "res": res,
        "log_cpm": log_cpm,
    }
    bv.io.save(sc)
    results.write_bytes(pickle.dumps(out))
    return SimpleNamespace(sc=sc, **out)


def _stim_against_ctrl(
    sc: bv.SingleCells, cell_type: str
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """edgeR on the summed counts of every sample, and their log2 CPM."""
    cells = sc.obs(filtered=True).filter(cell_type=cell_type)
    design = cells.select("sample", "condition", "donor").unique().sort("sample")
    of = {s: cells.filter(sample=s)["cell_id"].to_list() for s in design["sample"]}
    bulk = bv.de.get_pseudobulked(sc, of, return_format="dense", verbose=0)
    # genes by samples, as edgeR wants them
    sums = np.asarray(bulk.counts, dtype=float)
    sums = sums if sums.shape[1] == design.height else sums.T
    names = list(bulk.gene_ids)
    donors = design["donor"].unique().sort().to_list()
    model = pl.DataFrame(
        {
            "intercept": np.ones(design.height),
            **{d: (design["donor"] == d).cast(float) for d in donors[1:]},
            "stim": (design["condition"] == "stim").cast(float),
        }
    )
    log_cpm = np.log2(sums / sums.sum(axis=0) * 1e6 + 1)
    values = pl.DataFrame(
        {"condition": design["condition"], **dict(zip(names, log_cpm, strict=True))}
    )
    return bv.de.run_edger_ql(sums, model, names, coef="stim"), values


def kang_sweep() -> bv.nmf.NmfKSweepResult:
    """Consensus NMF of the Kang cells with 4 to 12 programmes, a few minutes."""
    results = CACHE / "kang_sweep.pkl"
    if not results.exists():
        sweep = bv.nmf.nmf_k_sweep(kang().sc, range(4, 13), n_runs=10, verbose=0)
        results.write_bytes(pickle.dumps(sweep))
    return pickle.loads(results.read_bytes())


def kang_programmes() -> pl.DataFrame:
    """The weights of 6 programmes from every Kang sample, factorised by itself."""
    results = CACHE / "kang_programmes.parquet"
    if not results.exists():
        sc = kang().sc
        weights = None
        for sample in sc.obs(filtered=True)["sample"].unique().sort():
            cells = sc.obs(filtered=True).filter(sample=sample)["cell_id"].to_list()
            res = bv.nmf.consensus_nmf(sc, k=6, n_runs=10, cell_ids=cells, verbose=0)
            own = bv.nmf.get_w(res).rename(lambda c, s=sample: c.replace("comp", s))
            weights = own if weights is None else weights.join(own, on="gene_id")
        assert weights is not None
        weights.write_parquet(results)
    return pl.read_parquet(results)


def kang_activity() -> SimpleNamespace:
    """Transcription factor activity in the Kang cells, with the CollecTRI network.

    `cells` has the UMAP and the score of STAT1 in every cell, `scores` a
    score per factor and cell type (stim against ctrl), `targets` the genes behind
    the scores in CD14 monocytes.
    """
    results = CACHE / "kang_activity.pkl"
    if not results.exists():
        k = kang()
        url = "https://zenodo.org/records/8192729/files/CollecTRI_regulons.csv"
        net = pl.read_csv(url).select("source", "target", "weight")
        one = net.filter(pl.col("source") == "STAT1")
        activity = bv.pathways.lm_activity(k.sc, one, verbose=0)
        assert isinstance(activity, bv.pathways.ScMatrixRes)
        cells = activity.frame().rename({"STAT1": "STAT1 activity"})
        embedding = bv.pl.extract_embedding_data(k.sc, "umap", obs_cols=["cell_type"])
        assert embedding["cell_id"].equals(cells["cell_id"])
        scores, targets = [], None
        for cell_type in k.sc.obs(filtered=True)["cell_type"].unique().sort():
            res, _ = _stim_against_ctrl(k.sc, cell_type)
            # the z value with the p-value of edgeR
            size = norm.isf(res["p_value"].to_numpy() / 2)
            z = res.select(
                target="feature_id", z=pl.col("log_fc").sign() * pl.Series(size)
            )
            scores.append(_ulm(z, net).with_columns(cell_type=pl.lit(cell_type)))
            if cell_type == "CD14 mono":
                targets = net.join(z, on="target")
        out = {
            "cells": pl.concat([embedding, cells.drop("cell_id")], how="horizontal"),
            "scores": pl.concat(scores),
            "targets": targets,
        }
        results.write_bytes(pickle.dumps(out))
    return SimpleNamespace(**pickle.loads(results.read_bytes()))


def kang_by_type() -> pl.DataFrame:
    """edgeR, stim against ctrl, in every cell type: a row per gene and cell type.

    `pct_exp` is the percent of the cells of that type that express the gene.
    """
    results = CACHE / "kang_by_type.parquet"
    if not results.exists():
        sc = kang().sc
        tables = [
            _stim_against_ctrl(sc, t)[0].with_columns(cell_type=pl.lit(t))
            for t in sc.obs(filtered=True)["cell_type"].unique().sort()
        ]
        table = pl.concat(tables)
        genes = table["feature_id"].unique().sort().to_list()
        share = bv.pl.extract_dot_plot_data(sc, genes, "cell_type").select(
            pl.col("gene").cast(pl.String).alias("feature_id"),
            pl.col("group").cast(pl.String).alias("cell_type"),
            "pct_exp",
        )
        table = table.with_columns(pl.col("feature_id", "cell_type").cast(pl.String))
        table.join(share, on=["feature_id", "cell_type"], how="left").write_parquet(
            results
        )
    return pl.read_parquet(results)


def _ulm(z: pl.DataFrame, net: pl.DataFrame, tmin: int = 5) -> pl.DataFrame:
    """The t value of z on the weights of every source, over all tested genes."""
    y = z["z"].to_numpy()
    of = net.join(z, on="target").group_by("source")
    sums = of.agg(
        n=pl.len(), w=pl.col("weight").sum(), ww=(pl.col("weight") ** 2).sum(),
        wz=(pl.col("weight") * pl.col("z")).sum(),
    )  # fmt: skip
    r = (pl.col("wz") - pl.col("w") * y.mean()) / (
        (pl.col("ww") - pl.col("w") ** 2 / len(y)) * len(y) * y.var()
    ).sqrt()
    scores = sums.filter(pl.col("n") >= tmin).select("source", r=r)
    t = pl.col("r") * ((len(y) - 2) / (1 - pl.col("r") ** 2)).sqrt()
    return scores.select("source", score=t).sort("source")


def kang_metacells() -> bv.MetaCells:
    """The Kang cells as 330 SEACells, some 75 cells each, with their quality."""
    results = CACHE / "kang_metacells"
    if not results.exists():
        sc = kang().sc
        mc = bv.metacells.generate_seacells(
            sc,
            bv.params.SeacellsParams(n_sea_cells=330),
            embd_to_use="harmony",
            verbose=0,
        )
        bv.metacells.calc_meta_cell_purity(
            mc,
            sc.obs()["cell_type"].to_list(),
            add_additional_info="top_two_labels",
            add_entropy=True,
        )
        bv.metacells.calc_diffusion_coordinates(mc, sc.cache.knn, verbose=0)
        bv.metacells.calc_manifold_metrics(mc)
        bv.metacells.save_metacells(mc, results)
    return bv.metacells.load_metacells(results)


def pbmc_mito() -> pl.DataFrame:
    """The cells of three PBMC samples (10x Genomics), nothing filtered out.

    `sample`, `nnz`, `lib_size` and `mito`, the share of mitochondrial counts.
    """
    results = CACHE / "pbmc_mito.parquet"
    if not results.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        batches, multi = bv.io.download_pbmc_batches(), bv.io.download_pbmc_multiome()
        files = {
            "PBMC 3k": (bv.io.load_h5ad, batches / "pbmc3k.h5ad", "symbol_tenx"),
            "PBMC 4k": (bv.io.load_h5ad, batches / "pbmc4k.h5ad", "symbol_tenx"),
            "Multiome 3k": (
                bv.io.load_tenx_h5,
                multi / "pbmc_unsorted_3k_filtered_feature_bc_matrix.h5",
                "gene_name",
            ),
        }
        tables = []
        for name, (load, file, symbol) in files.items():
            with tempfile.TemporaryDirectory() as store:
                sc = load(store, file, qc=NO_QC, verbose=0)
                genes = sc.var().filter(pl.col(symbol).cast(str).str.starts_with("MT-"))
                bv.qc.gene_set_proportions(
                    sc, {"mito": genes["gene_id"].cast(str).to_list()}, verbose=0
                )
                tables.append(
                    sc.obs(filtered=True).select(
                        "nnz", "lib_size", "mito", sample=pl.lit(name)
                    )
                )
        pl.concat(tables).write_parquet(results)
    return pl.read_parquet(results)


def marrow() -> SimpleNamespace:
    """Palantir on 4,142 CD34+ marrow cells (Setty et al. 2019).

    `sc` with a UMAP, `fate` (`bv.traj.run_palantir`) and `trends`
    (`bv.traj.run_gene_trends` of the 1,500 most variable genes).
    """
    store, results = CACHE / "marrow", CACHE / "marrow.pkl"
    if results.exists():
        sc = bv.io.load_existing(store)
        return SimpleNamespace(sc=sc, **pickle.loads(results.read_bytes()))
    sc = bv.io.load_h5ad(store, bv.io.download_marrow_cd34(), qc=NO_QC, verbose=0)
    bv.pp.find_hvg(sc, hvg_no=1500, verbose=0)
    bv.pp.calculate_pca(sc, 50, verbose=0)
    bv.graph.find_neighbours(sc, verbose=0)
    bv.embed.umap(sc)
    # the start and the ends that the Palantir tutorial takes
    ends = {
        "Erythroid": "Run4_200562869397916",
        "Monocyte": "Run5_134936662236454",
        "Dendritic": "Run5_131097901611291",
    }
    fate = bv.traj.run_palantir(
        sc, "Run5_164698952452459", terminal_states=ends, verbose=0
    )
    assert fate is not None
    known = ["CD34", "GATA1", "MPO", "IRF8"]
    genes = list(dict.fromkeys([*known, *np.array(sc.gene_ids())[sc.map.hvg]]))
    trends = bv.traj.run_gene_trends(sc, fate, features=genes, verbose=0)
    bv.io.save(sc)
    results.write_bytes(pickle.dumps({"fate": fate, "trends": trends}))
    return marrow()


def multiome() -> SimpleNamespace:
    """The ATAC side of 3k PBMCs (10x Genomics, CC BY 4.0)."""
    results = CACHE / "atac.pkl"
    if not results.exists():
        files = bv.io.download_pbmc_multiome()
        name = "pbmc_unsorted_3k"
        sc = bv.io.load_atac_tenx(
            CACHE / "atac", files / f"{name}_filtered_feature_bc_matrix.h5", verbose=0
        )
        tss, lengths = bv.atac.fragment_profiles(
            sc,
            files / f"{name}_atac_fragments.tsv.gz",
            files / "gencode.v32.primary_assembly.annotation.gtf.gz",
        )
        out = {
            "tss": tss,
            "lengths": lengths,
        }
        results.write_bytes(pickle.dumps(out))
    return SimpleNamespace(**pickle.loads(results.read_bytes()))


def multiome_links() -> pl.DataFrame:
    """The peaks around LYZ and their correlation with it, in the same 3k PBMCs.

    `bv.atac.peak_to_gene` over fine Leiden clusters of the RNA, every tested
    pair kept (`fdr=None`).
    """
    results = CACHE / "multiome_links.parquet"
    if not results.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        files = bv.io.download_pbmc_multiome()
        h5 = files / "pbmc_unsorted_3k_filtered_feature_bc_matrix.h5"
        with tempfile.TemporaryDirectory() as store:
            bv.io.load_tenx_h5(store, h5, verbose=0)
            mm = bv.SingleCellsMultiModal(store)
            bv.atac.add_atac_tenx(mm, h5, overwrite=True, verbose=0)
            bv.pp.find_hvg(mm, hvg_no=2000, verbose=0)
            bv.pp.calculate_pca(mm, 30, verbose=0)
            bv.graph.find_neighbours(mm, verbose=0)
            bv.graph.find_clusters(mm, res=20.0, name="fine")
            links = bv.atac.peak_to_gene(
                mm,
                files / "gencode.v32.primary_assembly.annotation.gtf.gz",
                "fine",
                fdr=None,
                verbose=0,
            )
        links.filter(pl.col("gene_name") == "LYZ").write_parquet(results)
    return pl.read_parquet(results)


if __name__ == "__main__":
    print(kang().sc, marrow(), multiome(), multiome_links())
