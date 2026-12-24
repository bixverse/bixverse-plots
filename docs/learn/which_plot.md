# Which plot do I need?

Find your question on the left. The link on the right opens the plot, with the shortest call
first. A link without a drawing is a short example in matplotlib.

## What cells do I have?

| I want to see | Plot |
| --- | --- |
| all cells at once, by type or sample | [![](../img/thumb/embedding_plot.svg) Map of cells](../plots/embeddings.md#embedding_plot) |
| how many cells there are of each type | [![](../img/thumb/abundance_plot.svg) Cell counts](../plots/abundance.md#abundance_plot) |
| which clusters are which cell types | [![](../img/thumb/flow_plot.svg) Flow](../plots/abundance.md#flow_plot) |
| which cell types are alike | [![](../img/thumb/paga_plot.svg) PAGA graph](../plots/embeddings.md#paga_plot) |

On a map, only trust that neighbours are alike. The size of an island and the distance to
the next one mean little. Do not read cell numbers from a map either, take the cell counts.

## Are the cells good?

| I want to see | Plot |
| --- | --- |
| whether samples differ, and which cells are far off | [![](../img/thumb/density_plot.svg) Density by sample](../plots/qc.md#density_plot) |
| cells with many counts but few genes | [![](../img/thumb/joint_plot.svg) Counts and genes](../plots/qc.md#joint_plot) |
| dying cells | [![](../img/thumb/mito_plot.svg) Mitochondrial share](../plots/qc.md#mito_plot) |

Judge the cells of each sample by themselves, never those of a cell type. T cells have fewer
genes than monocytes, and that is not a fault.

## What goes into the map?

| I want to see | Plot |
| --- | --- |
| which genes vary most | [![](../img/thumb/hvg_plot.svg) Variable genes](../plots/preprocessing.md#hvg_plot) |
| how many principal components to keep | [How many components](../plots/preprocessing.md#components) |

## Where is a gene expressed?

| I want to see | Plot |
| --- | --- |
| one to four genes on the map | [![](../img/thumb/feature_plot.svg) Gene on the map](../plots/embeddings.md#feature_plot) |
| many genes in every cell type | [![](../img/thumb/dot_plot.svg) Dot plot](../plots/expression.md#dot_plot) |
| the same, with the spread of the cells | [![](../img/thumb/stacked_violin_plot.svg) Stacked violins](../plots/expression.md#stacked_violin_plot) |
| whether single cells or samples agree | [![](../img/thumb/heatmap_plot.svg) Heatmap](../plots/expression.md#heatmap_plot) |
| whether the same cells have two genes | [![](../img/thumb/feature_scatter_plot.svg) Gene against gene](../plots/expression.md#feature_scatter_plot) |

Start with the dot plot. It takes little space and shows both how many cells have a gene and
how much. It hides whether all cells are alike, and for that there are the stacked violins.

## Does one number differ between groups?

| I want to see | Plot |
| --- | --- |
| a gene in many cells | [![](../img/thumb/violin_plot.svg) Violin](../plots/distributions.md#violin_plot) |
| one value per donor, or many groups | [![](../img/thumb/box_plot.svg) Box plot](../plots/distributions.md#box_plot) |
| the shape and exact quartiles | [![](../img/thumb/violin_box_plot.svg) Violin and box](../plots/distributions.md#violin_box_plot) |
| the shape and some of the cells | [![](../img/thumb/raincloud_plot.svg) Raincloud](../plots/distributions.md#raincloud_plot) |

With fewer than about 20 values, take the box plot: it shows every value as a dot, while the
shape of a violin would be a guess. All four write p-values, see [p-values on a
plot](statistics.md).

## Which genes change between conditions?

| I want to see | Plot |
| --- | --- |
| all genes of a test | [![](../img/thumb/volcano_plot.svg) Volcano](../plots/differential.md#volcano_plot) |
| whether all samples agree on the top genes | [![](../img/thumb/deg_heatmap_plot.svg) Heatmap of top genes](../plots/differential.md#deg_heatmap_plot) |

Both draw the result of a test that you ran before. Test samples, not single cells:
[p-values on a plot](statistics.md#do-not-test-cells) says why.

## Which transcription factors are active?

| I want to see | Plot |
| --- | --- |
| the factors that respond in every cell type | [![](../img/thumb/activity_heatmap_plot.svg) Activity by contrast](../plots/activity.md#activity_heatmap_plot) |
| the strongest factors of one comparison | [![](../img/thumb/bar_plot.svg) Strongest factors](../plots/activity.md#bar_plot) |
| whether many genes agree on a score | [![](../img/thumb/activity_target_plot.svg) Genes behind a score](../plots/activity.md#activity_target_plot) |

## Does the number of cells change?

| I want to see | Plot |
| --- | --- |
| the share of each type in each sample | [![](../img/thumb/composition_plot.svg) Composition](../plots/abundance.md#composition_plot) |
| where on the map cells become more or fewer | [![](../img/thumb/milo_nhood_plot.svg) Milo on the map](../plots/abundance.md#milo_nhood_plot) |
| the same, one row per cell type | [![](../img/thumb/milo_violin_plot.svg) Milo by cell type](../plots/abundance.md#milo_violin_plot) |

The composition plot shows shares and tests nothing. If one type grows, all others seem to
shrink.

## How do cells develop?

| I want to see | Plot |
| --- | --- |
| where the paths go | [![](../img/thumb/trajectory_plot.svg) Branches](../plots/trajectories.md#trajectory_plot) |
| where each cell will probably end | [![](../img/thumb/feature_plot.svg) Fate on the map](../plots/trajectories.md#fate_map) |
| the same for a few cells | [Fates of a few cells](../plots/trajectories.md#fate_bars) |
| which cells belong to each path | [Cells of a branch](../plots/trajectories.md#branch_cells) |
| when a gene goes up or down | [![](../img/thumb/gene_trend_plot.svg) Gene trends](../plots/trajectories.md#gene_trend_plot) |
| the same for many genes | [![](../img/thumb/gene_trend_heatmap_plot.svg) Heatmap of trends](../plots/trajectories.md#gene_trend_heatmap_plot) |

Do not use these for cells that do not turn into each other, such as the cells of adult
blood. The methods always give an order, also where there is none.

## Which genes work together?

| I want to see | Plot |
| --- | --- |
| how many programmes to look for | [Number of programmes](../plots/programmes.md#k) |
| the top genes of each programme | [![](../img/thumb/program_plot.svg) Top genes](../plots/programmes.md#program_plot) |
| which genes programmes share | [![](../img/thumb/program_heatmap_plot.svg) Weights](../plots/programmes.md#program_heatmap_plot) |
| where programmes are used | [![](../img/thumb/feature_plot.svg) Score on the map](../plots/programmes.md#score_map) |
| which cell types use them | [![](../img/thumb/nmf_usage_plot.svg) Score by cell](../plots/programmes.md#nmf_usage_plot) |
| whether they come back in every sample | [![](../img/thumb/program_similarity_plot.svg) Similarity](../plots/programmes.md#program_similarity_plot) |

## Did the ATAC-seq work?

| I want to see | Plot |
| --- | --- |
| whether the pieces have the right length | [![](../img/thumb/fragment_length_plot.svg) Fragment length](../plots/atac.md#fragment_length_plot) |
| whether the cuts are at the start of genes | [![](../img/thumb/tss_profile_plot.svg) TSS profile](../plots/atac.md#tss_profile_plot) |
| which components only measure depth | [![](../img/thumb/lsi_depth_plot.svg) LSI and depth](../plots/atac.md#lsi_depth_plot) |
| which peaks go with a gene | [![](../img/thumb/peak_to_gene_plot.svg) Peaks and a gene](../plots/atac.md#peak_to_gene_plot) |

## Are my metacells good?

| I want to see | Plot |
| --- | --- |
| whether they cover all cells | [![](../img/thumb/metacell_embedding_plot.svg) Metacells on the map](../plots/metacells.md#metacell_embedding_plot) |
| their size and purity | [![](../img/thumb/box_plot.svg) Metacell quality](../plots/metacells.md#quality) |
