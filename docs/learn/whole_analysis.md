# A whole analysis in figures

From raw counts to the figure of a paper, one question at a time. Each step has the
question, the code, the picture, and what the picture says.

Paste the blocks in order. If you have not installed the package yet, start with [Your first
plot](first_plot.md). The code of this page takes about a minute, after a download of 218
MB.

The question of the study is what interferon beta does to blood cells. Eight donors gave
blood, and half of the cells of each were treated for six hours.

## Load the counts

```python
import bixverse as bv
import bixverse.embed  # needed for the UMAP
import bixverse_plots as bp
import polars as pl

file = bv.io.download_kang_pbmc()
sc = bv.io.load_h5ad(
    directory="kang_analysis",
    h5_path=file,
    verbose=0,
)

# shorter names for the cell types
short = {
    "CD4 T cells": "CD4 T",
    "CD8 T cells": "CD8 T",
    "NK cells": "NK",
    "B cells": "B cell",
    "CD14+ Monocytes": "CD14 mono",
    "FCGR3A+ Monocytes": "CD16 mono",
    "Dendritic cells": "DC",
    "Megakaryocytes": "Megakaryocyte",
}
donor = pl.col("ind").cast(pl.String)
condition = pl.col("stim").cast(pl.String)
cell_type = pl.col("cell").cast(pl.String)
sc.add_obs(
    frame=sc.obs().select(
        "cell_idx",
        cell_type=cell_type.replace(short),
        donor=donor,
        condition=condition,
        # such as "101 ctrl"
        sample=donor + pl.lit(" ") + condition,
    )
)
```

There are 16 samples: eight donors, each with a control and a treated half.

## Which cells are good?

A droplet can hold a broken cell, with few genes, or two cells at once, with too many. The
authors recognised droplets with cells of two donors by their DNA. We drop those first, then
look for cells that are far from the rest of their own sample.

```python
cells = sc.obs().filter(
    pl.col("multiplets") == "singlet"
)
# nnz: the number of genes found in a cell
genes = cells["nnz"].log10()
# each sample gets its own cutoffs
samples = cells["sample"].to_list()
qc = bv.qc.run_cell_qc(
    metrics={"log10_nnz": genes},
    cells_to_keep=cells["cell_idx"].to_numpy(),
    groups=samples,
)
bp.pl.density_plot(qc)
```

![Genes per cell in 16 samples, with two red cutoffs each](../img/analysis_qc.png){ width="490" height="634" }

Each hill is a sample and shows how many genes its cells have. The white line is the middle
cell. The tall red lines are the cutoffs of that sample, three median absolute deviations
from the middle (MAD, a standard deviation that ignores outliers), and every short red dash
is a cell beyond them. The red column on the right counts those cells.

The hills lie above each other, so no sample failed. The check flags 534 of 24,576 cells. We
keep the other 24,042.

```python
sc.set_cells_to_keep(
    cells=qc.cell_idx[~qc.combined]
)
```

!!! note "Judge cells within a sample, not within a cell type"

    Cell types differ in how many genes they use. If you set cutoffs by cell type, you throw away
    real cells of the types that vary most.

## Which genes, and how many components?

A map is built on the genes that differ between cells. `find_hvg` picks 2,000 of them.

```python
bv.pp.find_hvg(sc, verbose=0)
bp.pl.hvg_plot(sc)
```

![Mean against variability of every gene, the 2,000 selected ones coloured](../img/analysis_hvg.png){ width="410" height="311" }

Each dot is a gene. Further right it is expressed more, further up it varies more than genes
of that level usually do. The coloured ones were selected. At the top is haemoglobin (*HBB*)
from a few red blood cells, and below it are chemokines such as *CCL7* and *CCL8*, with
which immune cells call others.

```python
bv.pp.calculate_pca(sc, no_pcs=30, verbose=0)


def elbow(ax):
    spread = sc.cache.pca_singular_vals
    cells = len(sc.cache.pca_factors)
    ax.plot(
        range(1, 31),
        spread / (cells - 1) ** 0.5,
        "o-",
        color="#33383b",
    )
    ax.set_ylim(0)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Standard deviation")


bp.panel(elbow, letters=None).size(
    width=2.4, height=1.8
)
```

![Standard deviation of 30 principal components, falling and then flat](../img/analysis_elbow.png){ width="340" height="255" }

This one is plain matplotlib: `bp.panel` takes any function that draws on an axes.

The PCA sums these genes up in 30 components, the most important first. The curve drops
fast, then is nearly flat from about 15 to 20. We keep all 30: a few too many cost little,
while too few can hide a rare cell type.

## Do treated cells sit beside control cells?

In [Your first plot](first_plot.md) the two conditions lay apart, so that every cell type
appeared twice. Harmony shifts the components until the samples overlap.

```python
bv.integrate.harmony(
    sc,
    batch_column="condition",
    additional_batch_columns=["donor"],
    verbose=0,
)
bv.graph.find_neighbours(
    sc, embd_to_use="harmony", verbose=0
)
bv.embed.umap(sc)
bp.pl.embedding_plot(
    sc, embedding="umap", colour_by="condition"
)
```

![UMAP after Harmony, control and stimulated cells mixed](../img/analysis_condition.png){ width="500" height="446" }

Both colours are now in every island, so an island is a cell type and no longer a condition.
Harmony changed the map only. The counts are as they were, and the comparisons below use the
counts.

## What are the groups?

Clustering cuts the cells into groups without knowing their names.

```python
bv.graph.find_clusters(
    sc, res=0.3, name="clusters"
)
bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="clusters",
    labels=True,
)
```

![UMAP with 14 numbered clusters](../img/analysis_clusters.png){ width="480" height="452" }

There are 14, numbered from 0, the largest. On another computer the numbers can differ a
little. Known marker genes tell us what the clusters are:

```python
genes = ["CD3D", "IL7R", "CD8A", "NKG7"]
genes += ["GNLY", "MS4A1", "LYZ", "CD14"]
genes += ["FCGR3A", "FCER1A", "PPBP"]
bp.pl.dot_plot(
    sc, features=genes, groupby="clusters"
)
```

![Dot plot of eleven marker genes in 14 clusters](../img/analysis_markers.png){ width="580" height="540" }

A large dot means that most cells of the cluster have the gene. Yellow marks the cluster
that has the most of it, gene by gene. Cluster 2 has *MS4A1*, so B cells. Cluster 1 has
*LYZ* and *CD14*, the classical monocytes, and cluster 5 has *FCGR3A*, which is CD16.
Cluster 3 has *NKG7* and *GNLY* but little *CD3D*: NK cells. Cluster 4 has *CD3D*, *CD8A*
and *NKG7*: CD8 T cells. Cluster 7 has *PPBP*, the megakaryocytes.

The authors of the data named the cells as well. Do we agree?

```python
bp.pl.composition_plot(
    sc,
    groupby="cell_type",
    sample_key="clusters",
)
```

![Share of each cell type in 14 clusters](../img/analysis_names.png){ width="700" height="367" }

Each bar is a cluster, and its colours are the names of its cells. The large clusters are
mostly one name. Three of them take in a second: cluster 1 holds CD14 monocytes and also
CD16 monocytes, cluster 3 NK cells and also CD8 T cells, and cluster 4 CD8 and some CD4 T
cells. These types have many genes in common, and no clustering cuts them cleanly. From here
on we use the names of the authors.

## Fix the colours once

`lineages` says which cell types belong together. Related types get shades of one colour,
and every plot that gets it uses the same order and colours.

```python
lineages = {
    "T and NK": ["CD4 T", "CD8 T", "NK"],
    "B": ["B cell"],
    "Myeloid": ["CD14 mono", "CD16 mono", "DC"],
    "Megakaryocyte": ["Megakaryocyte"],
}
bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="cell_type",
    lineages=lineages,
    labels=True,
)
```

![UMAP with the names of eight cell types](../img/analysis_types.png){ width="540" height="447" }

## Does interferon change the mix of cells?

```python
bp.pl.composition_plot(
    sc,
    groupby="cell_type",
    sample_key="sample",
    group_key="condition",
    donor_key="donor",
    lineages=lineages,
)
```

![Share of each cell type in 16 samples, two bars per donor](../img/analysis_composition.png){ width="700" height="271" }

Each bar is a sample, and its colours are the shares of the cell types. Compare the two bars
of a donor: they are close. Donors differ far more from each other, for instance donor 1016
with many CD8 T cells.

A stacked bar cannot say whether a small change is real. A test for proportions can:

```python
shares = bv.de.test_proportions(
    sc,
    sample_col="sample",
    group_col="cell_type",
    design="~ donor + condition",
)
table = shares.select("group", "log_or", "fdr")
print(table.sort("fdr"))
```

```text
shape: (8, 3)
┌───────────────┬───────────┬──────────┐
│ group         ┆ log_or    ┆ fdr      │
│ ---           ┆ ---       ┆ ---      │
│ str           ┆ f64       ┆ f64      │
╞═══════════════╪═══════════╪══════════╡
│ NK            ┆ 0.254818  ┆ 0.009918 │
│ CD8 T         ┆ -0.214269 ┆ 0.034251 │
│ CD16 mono     ┆ 0.218068  ┆ 0.037347 │
│ DC            ┆ 0.415274  ┆ 0.045962 │
│ CD14 mono     ┆ -0.070887 ┆ 0.26861  │
│ B cell        ┆ -0.061069 ┆ 0.495734 │
│ CD4 T         ┆ -0.028667 ┆ 0.510603 │
│ Megakaryocyte ┆ 0.159118  ┆ 0.510603 │
└───────────────┴───────────┴──────────┘
```

`log_or` above zero means a larger share after treatment, and `fdr` is the adjusted p-value.
NK cells, CD16 monocytes and dendritic cells go up a little, CD8 T cells go down a little.
Their adjusted p-values lie between 0.01 and 0.05, so call these changes likely, not
certain. `log_or` is on a log2 scale: 0.25 for the NK cells is about 1.2 times the odds.

## Does one gene respond?

*CXCL10* calls other immune cells to a virus. Which cells make it?

```python
bp.pl.violin_box_plot(
    sc,
    groupby="cell_type",
    variable="CXCL10",
    split_by="condition",
    lineages=lineages,
    method="t-test",
    sample_key="donor",
    paired=True,
)
```

![Violins of CXCL10 in eight cell types, control and stimulated, with p-values](../img/analysis_gene.png){ width="700" height="279" }

The left half of each violin is control, the right half treated. Monocytes and dendritic
cells make the most. T and NK cells make it in few cells: their medians, the lines in the
boxes, stay at zero. The p-values over the cell types compare the means of the eight donors.
[p-values on a plot](statistics.md) explains why it has to be donors.

## Which genes respond?

Now all genes, in CD14 monocytes. Add up the counts of the cells of each sample (a
pseudobulk) and compare the 16 sums, donor by donor.

```python
obs = sc.obs(filtered=True)
mono = obs.filter(
    pl.col("cell_type") == "CD14 mono"
)
samples = (
    obs.select("sample", "donor", "condition")
    .unique()
    .sort("sample")
)
cells_of = {
    name: mono.filter(pl.col("sample") == name)[
        "cell_id"
    ].to_list()
    for name in samples["sample"]
}

# model.matrix(~ donor + condition) in R
others = samples["donor"].unique().sort()[1:]
design = samples.select(
    pl.lit(1.0).alias("intercept"),
    *[
        (pl.col("donor") == d)
        .cast(pl.Float64)
        .alias(d)
        for d in others
    ],
    (pl.col("condition") == "stim")
    .cast(pl.Float64)
    .alias("stim"),
)
results = bv.de.pseudobulk_dge(
    sc,
    cell_list=cells_of,
    design=design,
    coef="stim",
    verbose=0,
)
bp.pl.volcano_plot(
    results, groups=("ctrl", "stim")
)
```

![Volcano plot of stimulated against control CD14 monocytes](../img/analysis_volcano.png){ width="660" height="578" }

Each dot is a gene. To the right it is higher after treatment, to the left lower. The higher
up, the surer the change. The coloured genes pass both cutoffs, the dashed lines: 885 genes up
and 663 down.

Do the donors agree, and is it only the monocytes? Take the 12 most certain genes that go
up:

```python
top = (
    results.filter(pl.col("log_fc") > 1)
    .sort("fdr")["feature_id"][:12]
    .to_list()
)
bp.pl.heatmap_plot(
    sc,
    features=top,
    groupby="cell_type",
    sample_key="sample",  # one column per sample
    annotation_key="condition",
    lineages=lineages,
)
```

![Twelve genes in every sample of every cell type](../img/analysis_heatmap.png){ width="700" height="343" }

Every column is a sample. The genes were chosen in CD14 monocytes, where all eight treated
samples are red and all eight controls blue, so the donors agree. *IFITM1* and *NT5C3A* rise
in every cell type. *IL1RN* and *IL27* rise in monocytes and hardly anywhere else. A dotted
white column is a sample with fewer than ten cells of that type.

## The finished figure

Plots are put together with `|`, `/` or `bp.panel`. Each keeps its own code, and `design` is
a sketch of the layout: A and B side by side, C below them.

```python
umap = bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="cell_type",
    lineages=lineages,
)
bars = bp.pl.composition_plot(
    sc,
    groupby="cell_type",
    sample_key="sample",
    group_key="condition",
    donor_key="donor",
    lineages=lineages,
)
volcano = bp.pl.volcano_plot(
    results, groups=("ctrl", "stim")
)

figure = bp.panel(
    umap.title(title="Cell types"),
    volcano.title(
        title="Response of CD14 monocytes"
    ),
    bars.title(
        title="Cell types in every sample"
    ),
    design="AB\nCC",
    legend="bottom",
).size(width="page", height=7)
figure.save(path="figure_1.pdf")
figure
```

![A figure of three plots lettered a, b and c](../img/analysis_figure.png){ width="700" height="681" }

`"page"` is 7.2 inches, the width of a journal page. The letters come by themselves, and the
cell types share one legend. [Panels and saving](../panels.md) has the rest.
