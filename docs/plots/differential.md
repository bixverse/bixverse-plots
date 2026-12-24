# Differential expression

Which genes differ between two conditions? These plots draw the result of a test that was
done before, with one row per gene.

<div class="thumbs" markdown>

- [![](../img/thumb/volcano_plot.svg) Volcano](#volcano_plot)
- [![](../img/thumb/deg_heatmap_plot.svg) Heatmap of top genes](#deg_heatmap_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

CD14 monocytes of eight donors, treated with interferon beta against untreated. `data.py` is
on the [Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp

from data import kang

k = kang()
sc = k.sc

results = k.res  # a row per gene, from edgeR
log_cpm = k.log_cpm  # a row per sample
```

`results` has the columns `feature_id` (the gene), `log_fc` and `fdr`. [A whole
analysis](../learn/whole_analysis.md#which-genes-respond) shows how to get there.

</details>

## Volcano { #volcano_plot }

Which genes change, by how much, and how certain is it?

### Basic

```python
bp.pl.volcano_plot(results)
```

![Volcano plot of 5,125 genes with five named on each side](../img/basic_volcano.png){ width="660" height="578" }

### How to read it

- Each dot is a gene.
- Left and right is the log2 fold change: 1 is twice as high, 2 is four times, -1 is half.
  Genes on the right are higher in the treated cells.
- Up is certainty: the higher a gene, the smaller its FDR, the p-value adjusted for testing
  thousands of genes. 2 on this axis is an FDR of 0.01, and 3 is 0.001.
- The dashed lines are the cutoffs: an FDR below 0.05, and at least a doubling or halving.
- Red genes go up and blue ones down. They pass both cutoffs: 900 up and 653 down. All
  others are grey.
- The note at the bottom right gives the number of genes tested and the FDR cutoff. Write the
  fold change cutoff in your caption.
- The named genes are the five with the lowest FDR on each side.
- A triangle is a gene beyond the edge of the plot, or one with an FDR of exactly zero.

### Go further

#### Say what left and right mean

`groups` writes under the axis which group is higher on which side, the left one first.

```python
groups = ("ctrl", "stim")
bp.pl.volcano_plot(results, groups=groups)
```

![The volcano plot with higher in ctrl and higher in stim under the axis](../img/volcano.png){ width="660" height="578" }

#### Other cutoffs, more names

```python
bp.pl.volcano_plot(
    results,
    lfc_threshold=2,  # four times, or a quarter
    fdr_threshold=0.01,
    n_genes=8,  # names on each side
    groups=groups,
)
```

![Volcano plot with stricter cutoffs and eight names on each side](../img/volcano_cutoffs.png){ width="660" height="578" }

#### Name your own genes

```python
bp.pl.volcano_plot(
    results,
    highlight=[
        "ISG15",
        "STAT1",
        "IRF7",
        "CXCL10",
    ],
    feature_labels={"CXCL10": "CXCL10 (IP-10)"},
    groups=groups,
)
```

![Volcano plot with four chosen genes named](../img/volcano_genes.png){ width="660" height="578" }

#### A table with other column names

Say which columns to take. For the result of `bv.de.find_markers` that is `label="gene_id",
log_fc="lfc"`, and for DESeq2 usually `label="gene", log_fc="log2FoldChange", fdr="padj"`.

??? info "All arguments of `volcano_plot`"

    ::: bixverse_plots.pl.volcano_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Heatmap of top genes { #deg_heatmap_plot }

Do all samples agree on the top genes? It needs the `heatmap` extra, see
[Install](../learn/first_plot.md#install).

### Basic

```python
bp.pl.deg_heatmap_plot(
    log_cpm, results, "condition"
)
```

![Heatmap of the top 20 genes in 16 samples](../img/basic_deg_heatmap.png){ width="540" height="488" }

The arguments are the expression of every sample, the results for every gene, and the column
that says which samples belong together.

### How to read it

- Each row is a gene and each column a sample: eight control samples on the left, eight
  treated ones on the right.
- The colour is a z-score: red where the sample is above the mean of that gene, blue below.
  The scale stops at 2 standard deviations.
- The bars on the right are the log2 fold change, with the number beside them.
- The genes are the ten with the lowest FDR on each side.
- The tree on the left joins genes that behave alike. Its first split separates up from
  down.

A gene that is red in all eight treated samples goes up in every donor. If only two columns
were red, two donors would make the result.

### Go further

#### Which donor, and how high is the gene?

`id` puts the donors in the same order in both blocks and writes their names below. `level`
writes a column of the results beside the bars, here the average expression, which a z-score
hides.

```python
# the rows of log_cpm are sorted by sample
obs = sc.obs(filtered=True)
samples = obs.select("sample", "donor").unique()
donors = samples.sort("sample")["donor"]
bp.pl.deg_heatmap_plot(
    log_cpm.with_columns(donors),
    results,
    "condition",
    id="donor",
    level="log_cpm",
)
```

![The heatmap with donor names below and the average expression on the right](../img/deg_heatmap_donors.png){ width="590" height="516" }

??? info "All arguments of `deg_heatmap_plot`"

    ::: bixverse_plots.pl.deg_heatmap_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
