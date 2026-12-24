# Abundance

How many cells of each type are there, and does that change between conditions? The last
plot compares two ways to group the same cells, such as clusters and cell types.

<div class="thumbs" markdown>

- [![](../img/thumb/abundance_plot.svg) Cell counts](#abundance_plot)
- [![](../img/thumb/composition_plot.svg) Composition](#composition_plot)
- [![](../img/thumb/milo_nhood_plot.svg) Milo on the map](#milo_nhood_plot)
- [![](../img/thumb/milo_violin_plot.svg) Milo by cell type](#milo_violin_plot)
- [![](../img/thumb/flow_plot.svg) Flow](#flow_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, untreated and treated with interferon beta. `data.py` is on the
[Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp
import polars as pl

from data import kang

k = kang()
sc = k.sc  # the bixverse object, 24,673 cells

# the cells of two donors: four samples
names = [
    "101 ctrl",
    "101 stim",
    "107 ctrl",
    "107 stim",
]
four = sc.obs(filtered=True).filter(
    pl.col("sample").is_in(names)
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

## Cell counts { #abundance_plot }

How many cells of each type do I have?

### Basic

```python
bp.pl.abundance_plot(sc, "cell_type")
```

![Number of cells of eight cell types](../img/basic_abundance.png){ width="450" height="368" }

### How to read it

- The dot is the number of cells. The column on the right gives it exactly.
- The axis is logarithmic: from 100 to 1k to 10k is ten times as many each time. That way
  260 megakaryocytes and 10,389 CD4 T cells fit on one plot.
- So do not compare the lengths of the lines. One that is twice as long is not twice as many
  cells. Read the numbers.

### Go further

#### Every sample

Before you compare conditions, check that each sample has enough cells of the type. With
`sample` each dot is a sample, and the black tick is their median. The numbers on the right
are still the totals.

```python
bp.pl.abundance_plot(
    sc,
    "cell_type",
    sample="sample",
    lineages=lineages,
)
```

![Cells of each type in 16 samples](../img/abundance_sample.png){ width="450" height="424" }

Half of the samples have 14 megakaryocytes or fewer. That is too few to compare the
conditions.

??? info "All arguments of `abundance_plot`"

    ::: bixverse_plots.pl.abundance_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Composition { #composition_plot }

What share of each sample does each cell type have? A stacked bar plot, like
`geom_bar(position = "fill")` in ggplot2.

### Basic

```python
bp.pl.composition_plot(
    four, "cell_type", "sample"
)
```

![Share of eight cell types in four samples](../img/basic_composition.png){ width="360" height="366" }

### How to read it

- Each bar is a sample, and each colour a cell type. The height of a colour is the share of
  that type among the cells of the sample.
- Every bar is 100% high, whether the sample is large or small. The grey numbers on top are
  the cells behind it.
- The shares depend on each other. If one type grows, the others shrink, even if their
  number of cells stayed the same.
- The lowest type is the easiest to compare, because it starts at zero in every bar.

### Go further

#### Conditions side by side

`condition` groups the bars, and `id` puts the two samples of a donor next to each other.

```python
bp.pl.composition_plot(
    sc,
    "cell_type",
    "sample",
    condition="condition",
    id="donor",
    lineages=lineages,
)
```

![Composition of eight donors, untreated and treated side by side](../img/composition.png){ width="700" height="271" }

The plot tests nothing. For that there is `bv.de.test_proportions`, as in [A whole
analysis](../learn/whole_analysis.md#does-interferon-change-the-mix-of-cells), or Milo.

??? info "All arguments of `composition_plot`"

    ::: bixverse_plots.pl.composition_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Milo on the map { #milo_nhood_plot }

Where on the map do cells become more or fewer? Milo does not need cell types. It takes a
few thousand small groups of similar cells, called neighbourhoods, and tests in each: are
there more cells of one condition than of the other?

### Basic

```python
bp.pl.milo_nhood_plot(sc, k.milo)
```

![Milo neighbourhoods on the UMAP, red and blue where significant](../img/basic_milo_nhood.png){ width="440" height="453" }

`k.milo` comes from `bv.de.get_milor_abundances` and `bv.de.test_nhoods`.

### How to read it

- Each dot is a neighbourhood. Its size is its number of cells, see the key.
- Red ones have more treated cells, blue ones fewer. The darker, the larger the change. A
  log2 fold change of 1 is twice as many.
- Grey ones show no significant change.
- "1,294 of 2,974 neighbourhoods at spatial FDR ≤ 0.1" is the number of coloured ones and
  the cutoff. The spatial FDR is a p-value adjusted for thousands of tests that overlap,
  since a cell can be in several neighbourhoods.

Red lies beside blue inside one cell type. That does not mean more monocytes. Treatment
changed their expression, so they left the blue place and now fill the red one.

### Go further

#### Names, and which group is higher

`groups` writes at the ends of the colour scale what red and blue stand for, `labels=True`
names the cell types, and `alpha` sets the cutoff.

```python
bp.pl.milo_nhood_plot(
    sc,
    k.milo,
    groups=("ctrl", "stim"),
    labels=True,
    alpha=0.05,
)
```

![Milo neighbourhoods with cell type names and the group at each end of the scale](../img/milo_nhood_groups.png){ width="440" height="446" }

??? info "All arguments of `milo_nhood_plot`"

    ::: bixverse_plots.pl.milo_nhood_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Milo by cell type { #milo_violin_plot }

In which cell types does abundance change, and which way?

### Basic

```python
bp.pl.milo_violin_plot(k.milo)
```

![Fold change of the Milo neighbourhoods of eight cell types](../img/basic_milo_violin.png){ width="590" height="368" }

`bv.de.add_nhoods_info` has to run first. It gives each neighbourhood the cell type of most
of its cells.

### How to read it

- Each dot is a neighbourhood. Right of zero it has more treated cells, left of it fewer.
- Red and blue dots are significant, grey ones are not.
- The black tick is the median of the cell type. The pale shape behind the dots shows where
  most of them lie.
- The columns count the neighbourhoods: tested, significantly down, significantly up.

CD14 monocytes have 253 down and 243 up, with the tick near zero. Their number did not
change much, but their expression did.

### Go further

#### Which group is higher

```python
bp.pl.milo_violin_plot(
    k.milo,
    groups=("ctrl", "stim"),
    lineages=lineages,
)
```

![The same plot in blocks of lineages, with the group named on each side](../img/milo_violin_groups.png){ width="590" height="424" }

??? info "All arguments of `milo_violin_plot`"

    ::: bixverse_plots.pl.milo_violin_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Flow { #flow_plot }

Which clusters are which cell types? A Sankey plot, like `geom_alluvium` in ggalluvial.

### Basic

```python
bp.pl.flow_plot(sc, "leiden", "cell_type")
```

![Ribbons from clusters on the left to cell types on the right](../img/basic_flow.png){ width="500" height="466" }

### How to read it

- On the left are the clusters, on the right the cell types. The grey numbers are their
  cells.
- Each ribbon is a group of cells that has both labels. The thicker it is, the more cells.
- It has the colour of the cell type where it ends.
- Clusters are not in the order of their numbers. They stand where the fewest ribbons cross.

A cluster with one ribbon is one cell type. A cluster with several ribbons mixes types, and
a type that gets several ribbons was cut into pieces.

### Go further

#### Your order and titles

```python
bp.pl.flow_plot(
    sc,
    "leiden",
    "cell_type",
    lineages=lineages,
    titles={
        "leiden": "Leiden cluster",
        "cell_type": "Cell type",
    },
)
```

![The same ribbons, related cell types together](../img/flow.png){ width="530" height="469" }

??? info "All arguments of `flow_plot`"

    ::: bixverse_plots.pl.flow_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
