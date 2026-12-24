---
title: Gallery
hide:
  - navigation
  - toc
---

<div class="opening" markdown>
<div markdown>

# bixverse-plots

Single cell plots for papers, in Python. One function draws one plot from your
bixverse object, and several plots join into one figure.

New here? Start with [Your first plot](learn/first_plot.md). It takes five minutes.

Know your question? See [Which plot do I need?](learn/which_plot.md)

</div>
<div markdown>

```python
bp.pl.embedding_plot(sc, "umap", "cell_type")
```

![UMAP of 24,673 blood cells, one colour per cell type](img/basic_embedding.png){ width="690" height="594" }

</div>
</div>

## All plots

Every drawing opens the shortest call for that plot, how to read it, and what you
can add.

<div class="family" markdown>

### Embeddings

Where every cell sits, and what it is

<div class="thumbs" markdown>

- [![](img/thumb/embedding_plot.svg) Map of cells](plots/embeddings.md#embedding_plot)
- [![](img/thumb/feature_plot.svg) Gene on the map](plots/embeddings.md#feature_plot)
- [![](img/thumb/paga_plot.svg) PAGA graph](plots/embeddings.md#paga_plot)

</div>

</div>

<div class="family" markdown>

### Expression

How strongly the genes of each group are expressed

<div class="thumbs" markdown>

- [![](img/thumb/dot_plot.svg) Dot plot](plots/expression.md#dot_plot)
- [![](img/thumb/stacked_violin_plot.svg) Stacked violins](plots/expression.md#stacked_violin_plot)
- [![](img/thumb/heatmap_plot.svg) Heatmap](plots/expression.md#heatmap_plot)
- [![](img/thumb/feature_scatter_plot.svg) Gene against gene](plots/expression.md#feature_scatter_plot)

</div>

</div>

<div class="family" markdown>

### Distributions

One number per cell or donor, compared between groups

<div class="thumbs" markdown>

- [![](img/thumb/violin_plot.svg) Violin](plots/distributions.md#violin_plot)
- [![](img/thumb/box_plot.svg) Box plot](plots/distributions.md#box_plot)
- [![](img/thumb/violin_box_plot.svg) Violin and box](plots/distributions.md#violin_box_plot)
- [![](img/thumb/raincloud_plot.svg) Raincloud](plots/distributions.md#raincloud_plot)

</div>

</div>

<div class="family" markdown>

### Differential expression

Which genes change between two conditions

<div class="thumbs" markdown>

- [![](img/thumb/volcano_plot.svg) Volcano](plots/differential.md#volcano_plot)
- [![](img/thumb/deg_heatmap_plot.svg) Heatmap of top genes](plots/differential.md#deg_heatmap_plot)

</div>

</div>

<div class="family" markdown>

### Transcription factors

Which factors are active, and which genes say so

<div class="thumbs" markdown>

- [![](img/thumb/activity_heatmap_plot.svg) Activity by contrast](plots/activity.md#activity_heatmap_plot)
- [![](img/thumb/bar_plot.svg) Strongest factors](plots/activity.md#bar_plot)
- [![](img/thumb/activity_target_plot.svg) Genes behind a score](plots/activity.md#activity_target_plot)

</div>

</div>

<div class="family" markdown>

### Abundance

How many cells of each type, and where that changes

<div class="thumbs" markdown>

- [![](img/thumb/abundance_plot.svg) Cell counts](plots/abundance.md#abundance_plot)
- [![](img/thumb/composition_plot.svg) Composition](plots/abundance.md#composition_plot)
- [![](img/thumb/milo_nhood_plot.svg) Milo on the map](plots/abundance.md#milo_nhood_plot)
- [![](img/thumb/milo_violin_plot.svg) Milo by cell type](plots/abundance.md#milo_violin_plot)
- [![](img/thumb/flow_plot.svg) Flow](plots/abundance.md#flow_plot)

</div>

</div>

<div class="family" markdown>

### Quality control

Which cells to keep

<div class="thumbs" markdown>

- [![](img/thumb/density_plot.svg) Density by sample](plots/qc.md#density_plot)
- [![](img/thumb/joint_plot.svg) Counts and genes](plots/qc.md#joint_plot)
- [![](img/thumb/mito_plot.svg) Mitochondrial share](plots/qc.md#mito_plot)

</div>

</div>

<div class="family" markdown>

### Variable genes and PCA

Which genes and components the map is made from

<div class="thumbs" markdown>

- [![](img/thumb/hvg_plot.svg) Variable genes](plots/preprocessing.md#hvg_plot)

</div>

</div>

<div class="family" markdown>

### ATAC

Whether the chromatin data are good, and which peaks go with a gene

<div class="thumbs" markdown>

- [![](img/thumb/fragment_length_plot.svg) Fragment length](plots/atac.md#fragment_length_plot)
- [![](img/thumb/tss_profile_plot.svg) TSS profile](plots/atac.md#tss_profile_plot)
- [![](img/thumb/lsi_depth_plot.svg) LSI and depth](plots/atac.md#lsi_depth_plot)
- [![](img/thumb/peak_to_gene_plot.svg) Peaks and a gene](plots/atac.md#peak_to_gene_plot)

</div>

</div>

<div class="family" markdown>

### Trajectories

What cells turn into, and which genes follow

<div class="thumbs" markdown>

- [![](img/thumb/trajectory_plot.svg) Branches](plots/trajectories.md#trajectory_plot)
- [![](img/thumb/gene_trend_plot.svg) Gene trends](plots/trajectories.md#gene_trend_plot)
- [![](img/thumb/gene_trend_heatmap_plot.svg) Heatmap of trends](plots/trajectories.md#gene_trend_heatmap_plot)

</div>

</div>

<div class="family" markdown>

### Gene programmes

Sets of genes that rise and fall together (NMF)

<div class="thumbs" markdown>

- [![](img/thumb/program_plot.svg) Top genes](plots/programmes.md#program_plot)
- [![](img/thumb/nmf_usage_plot.svg) Score by cell](plots/programmes.md#nmf_usage_plot)
- [![](img/thumb/program_heatmap_plot.svg) Weights](plots/programmes.md#program_heatmap_plot)
- [![](img/thumb/program_similarity_plot.svg) Similarity](plots/programmes.md#program_similarity_plot)

</div>

</div>

<div class="family" markdown>

### Metacells

Small groups of like cells, treated as one

<div class="thumbs" markdown>

- [![](img/thumb/metacell_embedding_plot.svg) Metacells on the map](plots/metacells.md#metacell_embedding_plot)

</div>

</div>

## Finished figures

Each is drawn by the code on its page. Press a picture to enlarge it.

<div class="figures" markdown>

![Three plots in one figure: a map of cell types, a dot plot of markers and the composition of every donor](img/panel.png){ width="690" height="623" }
[Three plots in one figure](panels.md)

![Violins of ISG15 in control and stimulated cells, with a p-value for every cell type](img/test_split.png){ width="690" height="377" }
[Violins with a test on the donors](plots/distributions.md#statistical-tests)

![Volcano plot with the top genes named](img/volcano.png){ width="690" height="604" }
[Genes that interferon changes in monocytes](plots/differential.md#volcano_plot)

![Heatmap of interferon genes, one column per sample](img/heatmap_samples.png){ width="690" height="307" }
[Interferon genes in every sample](plots/expression.md#heatmap_plot)

</div>

## Learn the package

Five pages, to read in this order.

1. [Your first plot](learn/first_plot.md): install, load a dataset, draw a map, save it
2. [A whole analysis in figures](learn/whole_analysis.md): from quality control to the final panel
3. [Which plot do I need?](learn/which_plot.md): from your question to the function
4. [How every plot works](learn/how_it_works.md): the arguments that all plots share
5. [p-values on a plot](learn/statistics.md): which test, and what it compares

## Install

Python 3.11 or newer. The package is not on PyPI yet, so it comes from GitHub:

```bash
pip install "bixverse-plots[heatmap] @ git+https://github.com/bixverse/bixverse-plots"
```

The `heatmap` extra is needed for the heatmaps only. To compute a UMAP you also need
`bixverse[embed]`, see [Your first plot](learn/first_plot.md#install).
