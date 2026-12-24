# Metacells

A metacell is a group of cells so alike that they can be added up to one. One cell misses
most of its genes, and a sum of 70 does not. SEACells makes them.

<div class="thumbs" markdown>

- [![](../img/thumb/metacell_embedding_plot.svg) Metacells on the map](#metacell_embedding_plot)
- [![](../img/thumb/box_plot.svg) Metacell quality](#quality)

</div>

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, untreated and treated with interferon beta. `data.py` is on the
[Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp
import polars as pl

from data import kang, kang_metacells

k = kang()
sc = k.sc  # the bixverse object, 24,673 cells
# from bv.metacells.generate_seacells
mc = kang_metacells()

# related types: sets their order and colours
lineages = {
    "T and NK": ["CD4 T", "CD8 T", "NK"],
    "B": ["B cell"],
    "Myeloid": ["CD14 mono", "CD16 mono", "DC"],
    "Megakaryocyte": ["Megakaryocyte"],
}
```

</details>

## Metacells on the map { #metacell_embedding_plot }

Do the metacells cover all cells, the rare ones too?

### Basic

```python
bp.pl.metacell_embedding_plot(
    sc, mc, "cell_type"
)
```

![330 metacells as circles over the UMAP](../img/basic_metacell_embedding.png){ width="510" height="445" }

### How to read it

- The pale dots are the cells, and each circle is a metacell.
- The larger the circle, the more cells it has.
- Its colour is the cell type of most of its cells. The number behind each name counts the
  metacells.

An island without circles is a group of cells that the metacells missed.

### Go further

#### Did a cell type get lost?

`kept=True` adds a percentage to each name: how many cells of that type are in a metacell
that is mostly of that type. The others were swallowed by a neighbour.

```python
bp.pl.metacell_embedding_plot(
    sc,
    mc,
    "cell_type",
    lineages=lineages,
    kept=True,
)
```

![The same map with the share of each cell type that was kept](../img/metacell_kept.png){ width="570" height="451" }

Of the CD4 T cells 96% were kept, of the megakaryocytes only 61%. Rare types lose most.

#### Coloured by a number

Any column of `mc.obs()` works. `mc_purity` is the share of the cells of a metacell that
have its most common type.

```python
bp.pl.metacell_embedding_plot(
    sc, mc, "mc_purity"
)
```

![Metacells coloured by purity](../img/metacell_purity.png){ width="480" height="444" }

#### Coloured by a gene

```python
bp.pl.metacell_embedding_plot(sc, mc, "ISG15")
```

![ISG15 in every metacell](../img/metacell_gene.png){ width="480" height="444" }

??? info "All arguments of `metacell_embedding_plot`"

    ::: bixverse_plots.pl.metacell_embedding_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Metacell quality { #quality }

Are the metacells good enough to work with? `mc.obs()` has one row per metacell, so every
plot that takes a table can draw it.

```python
types = [
    "CD4 T",
    "CD8 T",
    "NK",
    "B cell",
    "CD14 mono",
]
quality = mc.obs().filter(
    pl.col("mc_top_label").is_in(types)
)


def box(column, name, log=False):
    return bp.pl.box_plot(
        quality,
        "mc_top_label",
        column,
        lineages=lineages,
        log_scale=log,
        metric_labels={column: name},
    )


bp.panel(
    box("no_originating_cells", "Cells"),
    box("mc_purity", "Purity"),
    box("compactness", "Compactness", log=True),
    box("separation", "Separation", log=True),
    ncol=2,
    letters=None,
)
```

![Size, purity, compactness and separation of the metacells of five cell types](../img/basic_metacell_quality.png){ width="700" height="397" }

- **Cells** is the number of cells in the metacell.
- **Purity** is the share of its cells that have the same type. 1 is best.
- **Compactness** says how far its cells lie apart. Lower is better.
- **Separation** is the distance to the nearest other metacell. Higher is better.

Purity has a clear meaning. The last two have no unit: use them to compare two runs on the
same data, not as a cutoff.

## Genes in metacells

Every plot of the [Expression](expression.md) page takes metacells in place of cells.
Compare this with the same two genes in [single cells](expression.md#feature_scatter_plot).

```python
bp.pl.feature_scatter_plot(mc, "NKG7", "GNLY")
```

![NKG7 against GNLY, one dot per metacell](../img/metacell_genes.png){ width="450" height="380" }

Both genes are found in 221 of the 330 metacells, but in only 2,743 of the 24,673 cells.
