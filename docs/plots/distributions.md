# Distributions

One number per cell, compared between groups: a gene, the counts, a score. Four plots take
the same arguments, so change the name and the same data is drawn another way. All of them
can write [p-values](#statistical-tests).

<div class="thumbs" markdown>

- [![](../img/thumb/violin_plot.svg) Violin](#violin_plot)
- [![](../img/thumb/box_plot.svg) Box plot](#box_plot)
- [![](../img/thumb/violin_box_plot.svg) Violin and box](#violin_box_plot)
- [![](../img/thumb/raincloud_plot.svg) Raincloud](#raincloud_plot)

</div>

| Plot | Shows | Use it for |
| --- | --- | --- |
| Violin | Shape and quartiles | A gene in many cells |
| Box plot | Quartiles, whiskers, outliers | Many groups, or one value per donor |
| Violin and box | Shape and an exact box | When readers compare the quartiles too |
| Raincloud | Shape, box and some cells | When readers want to see the cells |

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

# a row per cell, like FetchData in Seurat
types = [
    "CD4 T",
    "CD8 T",
    "NK",
    "B cell",
    "CD14 mono",
]
cells = bv.pl.extract_gene_expression(
    sc,
    features=["CD74", "ISG15"],
    obs_cols=[
        "cell_type",
        "condition",
        "donor",
    ],
)
cells = cells.filter(
    pl.col("cell_type").is_in(types)
)

# related types: sets their order and colours
lineages = {
    "T and NK": ["CD4 T", "CD8 T", "NK"],
    "B": ["B cell"],
    "Myeloid": ["CD14 mono", "CD16 mono", "DC"],
    "Megakaryocyte": ["Megakaryocyte"],
}
```

</details>

The first argument can also be the object itself: `bp.pl.violin_plot(sc, groupby="cell_type",
variable="CD74")` draws all eight cell types. The table is there to show five.

## Violin { #violin_plot }

How high is a gene in each group, and is it so in all cells or only in some? Like `VlnPlot`
in Seurat or `geom_violin` in ggplot2.

### Basic

```python
bp.pl.violin_plot(cells, groupby="cell_type", variable="CD74")
```

![Violins of CD74 in five cell types](../img/basic_violin.png){ width="470" height="267" }

The arguments are the data, the column with the groups and the column with the numbers.

### How to read it

- The wider the shape at some height, the more cells have that value. All violins have the
  same greatest width, so the width does not say how many cells there are.
- The grey number on top does: 2,573 B cells.
- The white dot is the median. Half of the cells lie above it and half below.
- The dark bar is the middle half of the cells, from the first to the third quartile.
- A wide foot at zero is the cells without a count of the gene.

B cells have one shape around 4.6: nearly all of them have *CD74*. CD4 T cells have a wide
foot, and their median is zero: more than half have none. CD14 monocytes have a body and a
small foot.

### Go further

#### Two conditions side by side

`split_by` gives each condition one half of the violin, and the two stand back to back. The
numbers on top count the cells of each half.

```python
bp.pl.violin_plot(
    cells,
    groupby="cell_type",
    variable="ISG15",
    split_by="condition",
    lineages=lineages,
)
```

![Violins of ISG15, control on the left half and stimulated on the right](../img/violin_split.png){ width="470" height="267" }

#### How many cells have the gene at all?

A median of zero does not tell you whether 10% or 40% of the cells have the gene.
`detected=True` writes that share under the plot.

```python
bp.pl.violin_plot(
    cells,
    groupby="cell_type",
    variable="ISG15",
    split_by="condition",
    detected=True,
    lineages=lineages,
)
```

![Violins of ISG15 with the share of cells above zero](../img/violin_detected.png){ width="470" height="267" }

??? info "All arguments of `violin_plot`"

    ::: bixverse_plots.pl.violin_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Box plot { #box_plot }

Where is the middle of each group, and how far do the values spread? Like `geom_boxplot` in
ggplot2.

### Basic

```python
bp.pl.box_plot(cells, groupby="cell_type", variable="CD74")
```

![Box plots of CD74 in five cell types](../img/basic_box.png){ width="470" height="267" }

### How to read it

- The thick line is the median, and the box is the middle half of the cells.
- The whiskers, the thin lines, reach the last cell within 1.5 times the height of the box.
- Dots are the cells beyond the whiskers. They are not errors: among thousands of cells some
  always lie there.
- The grey number on top is the number of cells.

Compare this with the violin above. The boxes of the T cells begin at zero, with the median
on the floor. A box cannot show that some of these cells have the gene and others do not.
For a gene in single cells, take the violin.

### Go further

#### Many groups

This is where a box plot is at its best. Here are the counts per cell in all 16 samples.
`lib_size` gets a log axis without asking.

```python
bp.pl.box_plot(sc, groupby="sample", variable="lib_size")
```

![Box plots of the counts per cell in 16 samples](../img/box_samples.png){ width="700" height="227" }

#### One value per donor

Average the cells of each donor, then draw the averages. A box over 50 values or fewer shows
all of them as dots.

```python
donors = (
    cells.group_by(
        "cell_type", "condition", "donor"
    )
    .agg(pl.col("ISG15").mean())
    .sort("cell_type", "condition", "donor")
)
bp.pl.box_plot(
    donors,
    groupby="cell_type",
    variable="ISG15",
    split_by="condition",
    metric_labels={
        "ISG15": "ISG15, mean per donor"
    },
    lineages=lineages,
)
```

![Mean ISG15 of eight donors in five cell types](../img/box_donor.png){ width="470" height="267" }

#### Join the dots of a donor

`paired=True` draws a line between the two dots of each donor, and `sample_key` is the column that
says who is who. It shows whether the change goes the same way in everybody. The table must
have one row per donor in each box. The violins do not need that, they average the cells
themselves.

```python
n = pl.col("len")
total = n.sum().over("donor", "condition")
shares = (
    sc.obs(filtered=True)
    .group_by("donor", "condition", "cell_type")
    .len()
    .with_columns(share=100 * n / total)
    .filter(pl.col("cell_type").is_in(types))
    .sort("cell_type", "condition", "donor")
)
bp.pl.box_plot(
    shares,
    groupby="cell_type",
    variable="share",
    split_by="condition",
    paired=True,
    sample_key="donor",
    metric_labels={"share": "% of cells"},
    lineages=lineages,
)
```

![Share of five cell types per donor, the two conditions joined](../img/box_pair.png){ width="470" height="267" }

??? info "All arguments of `box_plot`"

    ::: bixverse_plots.pl.box_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Violin and box { #violin_box_plot }

What is the shape, and where exactly are the quartiles?

### Basic

```python
bp.pl.violin_box_plot(
    cells, groupby="cell_type", variable="CD74"
)
```

![Violins with a white box inside, CD74 in five cell types](../img/basic_violin_box.png){ width="470" height="267" }

### How to read it

- The coloured shape is the violin: wide where many cells are.
- The white box is the middle half of the cells and its line the median, as in a box plot.
- The whiskers reach the last cell within 1.5 times the height of the box.
- Cells beyond the whiskers have no dots. The tip of the violin shows how far they go.

### Go further

#### Two conditions side by side

```python
bp.pl.violin_box_plot(
    cells,
    groupby="cell_type",
    variable="ISG15",
    split_by="condition",
    lineages=lineages,
)
```

![Split violins with a box in each half, ISG15 in control and stimulated cells](../img/violin_box_split.png){ width="470" height="267" }

??? info "All arguments of `violin_box_plot`"

    ::: bixverse_plots.pl.violin_box_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Raincloud { #raincloud_plot }

What do the cells themselves look like?

### Basic

```python
bp.pl.raincloud_plot(cells, groupby="cell_type", variable="CD74")
```

![Rainclouds of CD74 in five cell types](../img/basic_raincloud.png){ width="470" height="267" }

### How to read it

- The cloud on the left is half a violin, of all cells.
- The white box is the box plot, also of all cells.
- The rain on the right is 300 cells drawn at random, since all of them would make one solid
  block. How far a dot lies to the side means nothing. It only keeps the dots apart.
- The grey number is the number of cells in the cloud and the box.

### Go further

#### Two conditions side by side

```python
bp.pl.raincloud_plot(
    cells,
    groupby="cell_type",
    variable="ISG15",
    split_by="condition",
    lineages=lineages,
)
```

![Rainclouds of ISG15, one for control and one for stimulated cells in each type](../img/raincloud_split.png){ width="600" height="268" }

A raincloud also takes the result of a quality control and draws its cutoffs, see [Cutoffs
on any distribution](qc.md#raincloud_plot).

??? info "All arguments of `raincloud_plot`"

    ::: bixverse_plots.pl.raincloud_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Add p-values { #statistical-tests }

Is the difference more than chance? `method=` writes p-values over either plot.
The arguments and their defaults are those of ggpubr in R, the names of the tests those of
scanpy, and SciPy does the computing. [p-values on a plot](../learn/statistics.md) explains
which test to take and why.

| Groups | Different donors in each | The same donors in each |
| --- | --- | --- |
| Two | `"t-test"` or `"wilcoxon"` | the same, with `paired=True` |
| Three or more | `"anova"` or `"kruskal"` | `"friedman"`, with `paired=True` |

Always name the donor column in `sample_key`. Otherwise each cell counts as an experiment of its
own, and almost every difference becomes significant.

### Two conditions in each cell type

The violins show the cells, and the test compares the means of the eight donors.

```python
bp.pl.violin_box_plot(
    cells,
    groupby="cell_type",
    variable="ISG15",
    split_by="condition",
    method="t-test",
    sample_key="donor",
    paired=True,
    lineages=lineages,
)
```

![Violins of ISG15 with a p-value for each cell type](../img/test_split.png){ width="560" height="306" }

The bracket shows what is compared, and the number is the p-value. The grey line under the
plot says which test it was, how many donors it had (n = 8), and that the five p-values were
adjusted by Holm's method.

### Stars

`label="p.signif"` writes stars. The line under the plot explains them.

```python
bp.pl.violin_box_plot(
    cells,
    groupby="cell_type",
    variable="ISG15",
    split_by="condition",
    method="t-test",
    sample_key="donor",
    paired=True,
    label="p.signif",
    lineages=lineages,
)
```

![The same violins with stars](../img/test_stars.png){ width="560" height="321" }

### Pairs that you choose

`comparisons` names the pairs, as in ggpubr. With `"friedman"`, `"kruskal"` or `"anova"` you
also get one p-value over all groups, the top line. These cell types come from the same
donors, so the test is paired.

```python
obs = sc.obs(filtered=True)
bp.pl.violin_box_plot(
    x=obs.filter(
        pl.col("cell_type").is_in(types)
    ),
    groupby="cell_type",
    variable="nnz",
    method="friedman",
    comparisons=[
        ("CD4 T", "CD8 T"),
        ("CD4 T", "CD14 mono"),
    ],
    sample_key="donor",
    paired=True,
    lineages=lineages,
)
```

![Genes per cell in five types, one p-value over all and two pairs](../img/test_global.png){ width="470" height="368" }

### Everything against one group

`ref_group` compares each group with the one you name, marked "ref." in the plot.

```python
treated = cells.filter(
    pl.col("condition") == "stim"
)
bp.pl.violin_box_plot(
    treated,
    groupby="cell_type",
    variable="ISG15",
    method="t-test",
    ref_group="CD14 mono",
    sample_key="donor",
    paired=True,
    lineages=lineages,
)
```

![ISG15 of stimulated cells, each cell type against CD14 monocytes](../img/test_reference.png){ width="470" height="302" }
