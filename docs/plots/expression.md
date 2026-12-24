# Expression

How strongly are genes expressed in each cell type? Four plots, from a summary per cell type
to every single cell.

<div class="thumbs" markdown>

- [![](../img/thumb/dot_plot.svg) Dot plot](#dot_plot)
- [![](../img/thumb/stacked_violin_plot.svg) Stacked violins](#stacked_violin_plot)
- [![](../img/thumb/heatmap_plot.svg) Heatmap](#heatmap_plot)
- [![](../img/thumb/feature_scatter_plot.svg) Gene against gene](#feature_scatter_plot)

</div>

| Plot | A mark is | Use it for |
| --- | --- | --- |
| Dot plot | A cell type | Many genes in little space |
| Stacked violins | The cells of a type, as a shape | Whether all cells of a type have the gene |
| Heatmap | One cell, or one sample | Whether cells or samples agree |
| Gene against gene | One cell | Whether two genes go together |

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, untreated and treated with interferon beta. `data.py` is on the
[Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp

from data import kang

k = kang()
sc = k.sc  # the bixverse object, 24,673 cells

# they mark T cells, B cells, monocytes, NK cells
genes = ["CD3D", "MS4A1", "LYZ", "NKG7"]

# related types: sets their order and colours
lineages = {
    "T and NK": ["CD4 T", "CD8 T", "NK"],
    "B": ["B cell"],
    "Myeloid": ["CD14 mono", "CD16 mono", "DC"],
    "Megakaryocyte": ["Megakaryocyte"],
}

# more marker genes, each with the group it marks
markers = {
    "CD3D": "T cells",
    "IL7R": "T cells",
    "CD8A": "T cells",
    "GNLY": "NK",
    "NKG7": "NK",
    "MS4A1": "B cells",
    "CD79B": "B cells",
    "LYZ": "Myeloid",
    "CD14": "Myeloid",
    "FCGR3A": "Myeloid",
    "FCER1A": "Myeloid",
    "PPBP": "Mega",
}
```

</details>

## Dot plot { #dot_plot }

Which cell types express which genes? Like `DotPlot` in Seurat.

### Basic

```python
bp.pl.dot_plot(sc, genes, "cell_type")
```

![Dot plot of four marker genes in eight cell types](../img/basic_dot.png){ width="420" height="361" }

### How to read it

- The size of a dot is the share of the cells of that type that have the gene at all. The
  key shows 25, 50, 75 and 100%.
- The colour is the mean expression in that type, all cells counted. It is scaled for each
  gene: the cell type with the highest mean is 1 (yellow), the lowest is 0 (dark).
- Yellow is the highest mean of that gene only. It is not the same value in two columns.
- So compare the colours down a column. Along a row, compare only the sizes.
- The strip beside each name only helps the eye along the row.

*MS4A1* has one yellow dot, in B cells, and next to nothing elsewhere: a good marker. *NKG7*
is in NK and in CD8 T cells, so it does not tell those two apart.

### Go further

#### Genes in blocks

`feature_grouping` is a dictionary from gene to group. It draws a bracket over each group
and orders the cell types so that the markers run down the diagonal.

```python
bp.pl.dot_plot(
    sc,
    grouping_variable="cell_type",
    feature_grouping=markers,
    lineages=lineages,
)
```

![Dot plot of twelve marker genes in brackets](../img/dot.png){ width="610" height="360" }

??? info "All arguments of `dot_plot`"

    ::: bixverse_plots.pl.dot_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Stacked violins { #stacked_violin_plot }

Do all cells of a type have the gene, or only some? The dot plot gives you a mean, and this
one the shape behind it. Like `VlnPlot(stack = TRUE)` in Seurat.

### Basic

```python
bp.pl.stacked_violin_plot(
    sc, genes, "cell_type"
)
```

![Violins of four genes in eight cell types](../img/basic_stacked_violin.png){ width="420" height="361" }

### How to read it

- Each row is a cell type and each column a gene. In each box, expression goes up from zero.
- The shape is wide where many cells are. A wide foot at the bottom means many cells without
  the gene. A flat line with a thin stem means that hardly any cell has it.
- "max", the grey number under each gene, is the value at the top of its boxes. Every gene
  has its own scale, so compare down a column.
- All violins have the same greatest width, so the width does not say how many cells there
  are.

*CD3D* in CD8 T cells has a foot and a body: some of these cells have no count of it, even
though it is a T cell gene. That is usual for a gene with few copies.

### Go further

#### Genes in blocks

`feature_grouping` and `lineages` work as in the dot plot.

```python
bp.pl.stacked_violin_plot(
    sc,
    grouping_variable="cell_type",
    feature_grouping=markers,
    lineages=lineages,
)
```

![Violins of twelve marker genes in brackets](../img/stacked_violin.png){ width="610" height="360" }

??? info "All arguments of `stacked_violin_plot`"

    ::: bixverse_plots.pl.stacked_violin_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Heatmap { #heatmap_plot }

Do the single cells of a type agree? Like `DoHeatmap` in Seurat. It needs the `heatmap`
extra, see [Install](../learn/first_plot.md#install).

### Basic

```python
bp.pl.heatmap_plot(sc, genes, "cell_type")
```

![Heatmap of four genes across single cells of eight types](../img/basic_heatmap.png){ width="700" height="163" }

### How to read it

- Each row is a gene and each thin column is one cell.
- The colour is a z-score: how far the cell is from the mean of that gene, in standard
  deviations. Red is above the mean, blue below, white is the mean. Beyond 2.5 the colour no
  longer changes.
- "200 cells per group, drawn at random": large types would otherwise fill the picture. The
  draw is the same every time. `max_cells_per_group` changes the number.
- Inside a type the cells are sorted by the genes that are high there, so a red block fades
  from left to right. That is the sorting, not a time course.
- In a narrow figure the names of the groups stand upright and need room, so give a height
  too, for example `.size(3.5, 2)`.

### Go further

#### Genes in blocks

```python
bp.pl.heatmap_plot(
    sc,
    grouping_variable="cell_type",
    feature_grouping=markers,
    lineages=lineages,
)
```

![Heatmap of twelve marker genes in blocks](../img/heatmap.png){ width="700" height="300" }

#### One column per sample

`average_by` takes the mean of each sample first. Now each column is a sample, and you see
whether all donors respond. `annotation` adds the grey strip and sorts the samples by it.

```python
response = {
    **dict.fromkeys(
        [
            "ISG15",
            "IFI6",
            "MX1",
            "ISG20",
            "IFIT3",
            "OAS1",
        ],
        "All cells",
    ),
    **dict.fromkeys(
        ["CXCL10", "CCL8", "TNFSF10", "IL1RN"],
        "Myeloid",
    ),
    **dict.fromkeys(["IL8", "VCAN"], "Down"),
}
bp.pl.heatmap_plot(
    sc,
    grouping_variable="cell_type",
    feature_grouping=response,
    average_by="sample",
    annotation="condition",
    lineages=lineages,
)
```

![Interferon genes, one column per sample](../img/heatmap_samples.png){ width="700" height="311" }

The first block turns red under interferon in every cell type, the second mostly in myeloid
cells. The third is high in untreated CD14 monocytes and falls. A white column with a dotted
line is a sample with fewer than ten cells of that type. Their mean would be mostly noise.

??? info "All arguments of `heatmap_plot`"

    ::: bixverse_plots.pl.heatmap_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Gene against gene { #feature_scatter_plot }

Do the same cells express both genes? Like `FeatureScatter` in Seurat.

### Basic

```python
bp.pl.feature_scatter_plot(sc, "NKG7", "GNLY")
```

![Scatter plot of NKG7 against GNLY, coloured by density](../img/basic_feature_scatter.png){ width="450" height="380" }

### How to read it

- Each dot is a cell, with *NKG7* on the x axis and *GNLY* on the y axis.
- The colour says how crowded the plot is at that place. Without it, a pile of a thousand
  dots would look like one.
- Dots on an axis have only one of the two genes.
- The grey line says that 2,743 cells have both. Cells with neither are not drawn.
- The slanted stripes come from the counts. A cell has one, two or three copies, never 1.5,
  and each such pair of counts makes a stripe.

### Go further

#### Hexagons

With many cells dots hide each other. `geom="hex"` counts the cells in small hexagons
instead.

```python
bp.pl.feature_scatter_plot(
    sc, "NKG7", "GNLY", geom="hex"
)
```

![The same two genes in hexagons coloured by the number of cells](../img/feature_scatter.png){ width="450" height="380" }

#### Coloured by cell type

Who are the cells with both genes? The numbers in the key count the cells drawn.

```python
bp.pl.feature_scatter_plot(
    sc,
    "NKG7",
    "GNLY",
    colour_by="cell_type",
    lineages=lineages,
)
```

![The same two genes, one colour per cell type](../img/feature_scatter_types.png){ width="530" height="376" }

??? info "All arguments of `feature_scatter_plot`"

    ::: bixverse_plots.pl.feature_scatter_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
