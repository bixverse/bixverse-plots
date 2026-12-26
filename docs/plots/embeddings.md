# Embeddings

An embedding is a map of the cells. Cells with similar expression lie close together. UMAP
is the usual one, and every plot here takes any other that the object holds.

<div class="thumbs" markdown>

- [![](../img/thumb/embedding_plot.svg) Map of cells](#embedding_plot)
- [![](../img/thumb/feature_plot.svg) Gene on the map](#feature_plot)
- [![](../img/thumb/paga_plot.svg) PAGA graph](#paga_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, untreated and treated with interferon beta. `data.py` is on the
[Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse as bv
import bixverse_plots as bp
import polars as pl

from data import kang

k = kang()
sc = k.sc  # the bixverse object, 24,673 cells

# related types: sets their order and colours
lineages = {
    "T and NK": ["CD4 T", "CD8 T", "NK"],
    "B": ["B cell"],
    "Myeloid": ["CD14 mono", "CD16 mono", "DC"],
    "Megakaryocyte": ["Megakaryocyte"],
}
```

</details>

## Map of cells { #embedding_plot }

Which groups of cells are there, and where do they lie? Like `DimPlot` in Seurat.

```python
bp.pl.embedding_plot(
    sc, embedding="umap", colour_by="cell_type"
)
```

![UMAP of 24,673 cells, one colour per cell type](../img/basic_embedding.png){ width="520" height="448" }

The arguments are the object, the name of the embedding, and the column of `obs` that
colours the cells.

### How to read it

- Every dot is a cell. The grey line at the top says how many are drawn.
- A colour is a cell type. The number behind each name is its number of cells.
- Cells that lie close have similar expression. The distance between two islands and the
  size of an island say little, because a UMAP stretches and squeezes them.
- The arrows name the axes. There are no numbers on them, since they have no unit.
- Long names or many groups can make the legend as wide as the map. Then put it below, with
  `.legend(loc="outside lower center")` on the plot. It folds into as many columns as fit, and
  `ncols=` sets the most.

### Go further

#### Names on the map, and related colours

`labels=True` writes the names beside the groups. `lineages` gives related cell types shades
of one colour, and puts them together in the legend.

```python
bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="cell_type",
    labels=True,
    lineages=lineages,
)
```

![UMAP with boxed names, related cell types in shades of one colour](../img/embedding.png){ width="520" height="448" }

#### Your own colours

Name a colour for every value. This works for any text column.

In the default colours, B cell and NK look alike to some colour-blind readers. Change them
with `colours=`, a colour for every value, or group the types with `lineages=`.

```python
bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="condition",
    colours={
        "ctrl": "#9aa5ab",
        "stim": "#a8323e",
    },
)
```

![UMAP coloured by condition, control grey and stimulated red](../img/embedding_condition.png){ width="480" height="448" }

#### A number per cell

A column of decimal numbers gets a colour scale, and so does one of more than 100 different
whole numbers. To colour by something new, take the table out, add a column and draw the
table.

```python
table = bv.pl.extract_embedding_data(
    sc, embedding="umap", obs_cols=["lib_size"]
)
table = table.with_columns(
    log10_counts=pl.col("lib_size").log10()
)
bp.pl.embedding_plot(
    table,
    embedding="umap",
    colour_by="log10_counts",
    cmap="cividis",
)
```

![UMAP coloured by the counts of every cell](../img/embedding_number.png){ width="450" height="446" }

#### Dots or hexagons { #geom }

`geom` sets how the cells are drawn. It works the same in `feature_plot`.

| `geom` | What you get | PDF of this map |
| --- | --- | --- |
| `"raster"`, the default | One dot per cell. In a PDF all dots are one sharp picture, the text stays text | 301 KB |
| `"points"` | The same dots, each a shape of its own that you can edit in Illustrator | 451 KB |
| `"hex"` | Hexagons that hold the cells of a small area | 11 KB |

```python
bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="cell_type",
    geom="hex",
)
```

![The UMAP in hexagons, each in the colour of its most common cell type](../img/embedding_hex.png){ width="520" height="448" }

A hexagon has the colour of the type that most of its cells have. With numbers it has their
mean. `bins` is the number of hexagons across the map, 60 here. Fewer make them
larger.

Hexagons help when there are so many cells that dots hide each other. They have a price:
the other types in a hexagon disappear, and one stray cell looks as large as a hundred. So
use dots to see whether groups mix, for example two conditions.

??? info "All arguments of `embedding_plot`"

    ::: bixverse_plots.pl.embedding_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Gene on the map { #feature_plot }

Which cells express a gene? Like `FeaturePlot` in Seurat.

```python
bp.pl.feature_plot(sc, features="LYZ")
```

![UMAP coloured by the expression of LYZ](../img/basic_feature.png){ width="290" height="290" }

### How to read it

- Grey cells have no count of the gene. That can also be bad luck: a gene with few copies is
  often missed in a single cell.
- For the others the colour is the expression, from dark (little) to yellow (much). It is
  the normalised value on a log scale.
- "24% of cells" is the share of all cells that have the gene.
- The colours stop at 4.9, and the few cells above it are yellow too. Without that limit
  those few would leave all others dark.

*LYZ* is a gene of monocytes and dendritic cells, and those islands light up.

### Go further

#### Several genes

Give a list. Every gene gets its own colour scale, with the numbers beside the map. So
compare cells within a map, not one map with the next.

```python
bp.pl.feature_plot(
    sc, features=["CD3D", "MS4A1", "LYZ"]
)
```

![CD3D, MS4A1 and LYZ, each on its own map](../img/feature.png){ width="700" height="253" }

#### One scale for all genes

With `scale_mode="shared"` yellow means the same in every map, so genes can be compared.
`feature_labels` renames a gene. There are three maps to a row, and four stand two by two.
`ncol` sets another number.

```python
bp.pl.feature_plot(
    sc,
    features=[
        "ISG15",
        "IFIT1",
        "CXCL10",
        "LYZ",
    ],
    scale_mode="shared",
    feature_labels={"CXCL10": "CXCL10 (IP-10)"},
)
```

![Four genes on one colour scale](../img/feature_shared.png){ width="510" height="587" }

#### A map for each condition

`split_by` draws one map per condition and one row per gene. Each row has one scale, so the
two conditions can be compared. The maps mix the cells of all donors. To test a difference,
use a [violin plot with donors](distributions.md#statistical-tests).

```python
bp.pl.feature_plot(
    sc,
    features=["ISG15", "CXCL10", "LYZ"],
    split_by="condition",
)
```

![ISG15, CXCL10 and LYZ in control and stimulated cells](../img/feature_split.png){ width="510" height="880" }

#### Hexagons

With dots, the cells that have the gene are drawn over those that do not. With `geom="hex"`
a hexagon has the mean of all its cells, with and without the gene. A few cells with a
stray count no longer stand out, and the islands that really use the gene do.

```python
bp.pl.feature_plot(
    sc,
    features=["CD3D", "MS4A1", "LYZ"],
    geom="hex",
)
```

![CD3D, MS4A1 and LYZ in hexagons coloured by the mean](../img/feature_hex.png){ width="700" height="253" }

Grey is the lowest 5% of the scale, as at the foot of the colour bar. "33% of cells" still
counts cells, not hexagons.

#### Other numbers

The first argument can be a table with a row per cell: `dim_1` and `dim_2` for its place, and
a column for every map. `value` says what the numbers are. Examples are the [score of gene
programmes](programmes.md#score_map) and the [fate of a cell](trajectories.md#fate_map).

The scale begins at zero. For scores that go below it, use `embedding_plot` with
`cmap="diverging"`.

??? info "All arguments of `feature_plot`"

    ::: bixverse_plots.pl.feature_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## PAGA graph { #paga_plot }

Which cell types are connected? PAGA counts how often the cells of two groups are
neighbours, compared with what chance would give.

```python
bp.pl.paga_plot(sc, paga_res=k.paga)
```

![PAGA graph of eight cell types over the UMAP](../img/basic_paga.png){ width="520" height="448" }

`k.paga` is the result of `bv.traj.run_paga(sc, cluster_col="cell_type")`.

### How to read it

- A circle is a cell type, and the key names it by its colour. It stands in the middle of
  its cells and grows with their number.
- A line joins two types whose cells are often neighbours. The thicker and darker it is, the
  stronger the connection. 1 is the highest value.
- "connectivity ≥ 0.1" at the top: weaker connections are not drawn.
- A line can bend. It does so only to get round a circle that it does not join.

A connection says that two types look alike. It does not say that one turns into the other:
these are blood cells that finished developing, and most types are still joined.

### Go further

#### Only the strong connections

```python
bp.pl.paga_plot(
    sc,
    paga_res=k.paga,
    threshold=0.5,
    lineages=lineages,
)
```

![PAGA graph with connections of 0.5 and more](../img/paga_strong.png){ width="520" height="448" }

??? info "All arguments of `paga_plot`"

    ::: bixverse_plots.pl.paga_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
