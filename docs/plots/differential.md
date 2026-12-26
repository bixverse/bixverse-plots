# Differential expression

Which genes differ between two conditions? These plots draw the result of a test that was
done before, with one row per gene.

<div class="thumbs" markdown>

- [![](../img/thumb/volcano_plot.svg) Volcano](#volcano_plot)
- [![](../img/thumb/volcano_heatmap_plot.svg) Volcano and heatmap](#volcano_heatmap_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

CD14 monocytes of eight donors, treated with interferon beta against untreated. `data.py` is
on the [Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp

from data import kang, kang_by_type

k = kang()
results = k.res  # a row per gene
# the same test in every cell type
by_cell_type = kang_by_type()
```

`results` has the columns `feature_id` (the gene), `log_fc` and `fdr`. [A whole
analysis](../learn/whole_analysis.md#which-genes-respond) shows how to get there.

</details>

## Volcano { #volcano_plot }

Which genes change, by how much, and how certain is it?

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

#### Points as one picture

Above 10,000 genes the points are one picture inside a PDF or SVG, and text and lines stay
sharp. `rasterized=True` does that for any number of genes, and `False` never does it. The
file gets smaller only with about 15,000 genes or more.

```python
bp.pl.volcano_plot(results, rasterized=True)
```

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

Say which columns to take. For the result of `bv.de.find_markers` that is `label_col="gene_id",
log_fc="lfc"`, and for DESeq2 usually `label_col="gene", log_fc="log2FoldChange", fdr="padj"`.

??? info "All arguments of `volcano_plot`"

    ::: bixverse_plots.pl.volcano_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Volcano and heatmap { #volcano_heatmap_plot }

Which genes change the most surely, and do they change in every cell type?

`by_group` has the same test done in every cell type, one row per gene and cell type, with a
`cell_type` column.

```python
bp.pl.volcano_heatmap_plot(
    results,
    by_group=by_cell_type,
    contrast="cell_type",
).title(title="CD14 monocytes")
```

![A volcano plot with a line from each of twenty genes to its row of a heatmap over eight cell types](../img/volcano_heatmap.png){ width="900" height="600" }

### How to read it

- The volcano is the test in CD14 monocytes, read as [above](#volcano_plot).
- The ringed genes are the ten with the lowest FDR on each side. A line runs from each to its
  name, the up genes above the down genes.
- A row of tiles follows each name, one tile per cell type. Red is higher in the treated cells
  and blue lower. Both ends of the colour bar are as far from zero.
- A cross is a gene that was not tested in that cell type, mostly because too few cells express
  it.
- The tiles show no p-value. A strong colour is a large change, not a certain one.

### Go further

#### Your own genes

`highlight` names exactly the genes you give. A gene that does not pass the cutoffs is grey.

```python
genes = [
    "ISG15",
    "CXCL10",
    "CCL8",
    "ACTB",
    "CD14",
    "IL1B",
]
bp.pl.volcano_heatmap_plot(
    results,
    by_group=by_cell_type,
    contrast="cell_type",
    highlight=genes,
).title(title="CD14 monocytes")
```

![The same plot for six chosen genes](../img/volcano_heatmap_genes.png){ width="900" height="492" }

#### Dots for the percent of cells

`pct` is a column of `by_group` with the percent of cells that express the gene, 0 to 100.
The tiles become dots of that size.

```python
bp.pl.volcano_heatmap_plot(
    results,
    by_group=by_cell_type,
    contrast="cell_type",
    pct="pct_exp",
    n_genes=5,
).title(title="CD14 monocytes")
```

![Dots sized by the percent of cells that express each gene](../img/volcano_heatmap_dots.png){ width="900" height="490" }

#### Names without the heatmap

```python
bp.pl.volcano_heatmap_plot(
    results, groups=("ctrl", "stim")
)
```

![A volcano plot with its genes named in a column beside it](../img/volcano_names.png){ width="660" height="615" }

??? info "All arguments of `volcano_heatmap_plot`"

    ::: bixverse_plots.pl.volcano_heatmap_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
