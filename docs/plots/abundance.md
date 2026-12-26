# Abundance

How many cells of each type are there, and does that change between conditions?

<div class="thumbs" markdown>

- [![](../img/thumb/composition_plot.svg) Composition](#composition_plot)
- [![](../img/thumb/milo_nhood_plot.svg) Milo on the map](#milo_nhood_plot)
- [![](../img/thumb/milo_violin_plot.svg) Milo by cell type](#milo_violin_plot)
- [![](../img/thumb/milo_forest_plot.svg) Milo forest plot](#milo_forest_plot)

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

## Composition { #composition_plot }

What share of each sample does each cell type have? A stacked bar plot, like
`geom_bar(position = "fill")` in ggplot2.

```python
bp.pl.composition_plot(
    four,
    groupby="cell_type",
    sample_key="sample",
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
- With many types or long names, `.legend(loc="outside lower center")` folds the legend into
  rows under the bars. `ncols` sets the most columns.

### Go further

#### Conditions side by side

`group_key` groups the bars, and `donor_key` puts the two samples of a donor next to each other.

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

```python
bp.pl.milo_nhood_plot(sc, milo_res=k.milo)
```

![Milo neighbourhoods on the UMAP, red and blue where significant](../img/basic_milo_nhood.png){ width="440" height="453" }

`k.milo` comes from `bv.de.get_milor_abundances` and `bv.de.test_nhoods`.

### How to read it

- Each coloured dot is a neighbourhood. Its size grows with its number of cells, see the key.
- Red ones have more treated cells, blue ones fewer. The darker, the larger the change. A
  log2 fold change of 1 is twice as many.
- Grey neighbourhoods show no significant change and are all drawn small. The palest dots
  behind are the cells.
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
    milo_res=k.milo,
    groups=("ctrl", "stim"),
    labels=True,
    alpha=0.05,
)
```

![Milo neighbourhoods with cell type names and the group at each end of the scale](../img/milo_nhood_groups.png){ width="440" height="444" }

??? info "All arguments of `milo_nhood_plot`"

    ::: bixverse_plots.pl.milo_nhood_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Milo by cell type { #milo_violin_plot }

In which cell types does abundance change, and which way?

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

## Milo forest plot { #milo_forest_plot }

The same question in one line per cell type.

```python
bp.pl.milo_forest_plot(k.milo)
```

![Median Milo fold change of eight cell types](../img/basic_milo_forest.png){ width="590" height="368" }

- The dot is the median fold change of the neighbourhoods of a cell type.
- It does not show how much they differ. A cell type can have a median near zero and many
  neighbourhoods that change: read the Down and Up columns, or the violins above.
- The columns, `lineages` and `groups` work as in the violins above.

??? info "All arguments of `milo_forest_plot`"

    ::: bixverse_plots.pl.milo_forest_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
