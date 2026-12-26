# Panels and saving

Put several plots in one lettered figure, as patchwork does in R. Then save the file for the
journal.

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, untreated and treated with interferon beta. `data.py` is on the
[Data](data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp
import matplotlib.pyplot as plt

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

## Side by side

Give each plot a name, then join them.

```python
umap = bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="cell_type",
    lineages=lineages,
)
gene = bp.pl.feature_plot(sc, features="LYZ")
umap | gene
```

![A map of the cells beside a map of LYZ](img/panel_basic.png){ width="700" height="343" }

| Write | You get |
| --- | --- |
| `a | b` or `a + b` | Side by side |
| `a / b` | One above the other |
| `a | b | c` | One row of three |
| `(a | b) / c` | Two above, one below |

The letters **a**, **b** come by themselves, and frames in one row or column line up.

Every plot gets a place of the same size. A map keeps its shape, so it gets no more room than
it can fill.

## One plot smaller

```python
genes = ["CD3D", "NKG7", "MS4A1", "LYZ"]
dots = bp.pl.dot_plot(
    sc,
    features=genes,
    groupby="cell_type",
    lineages=lineages,
)
volcano = bp.pl.volcano_plot(k.res)
bp.panel(dots, volcano, widths=[2, 1])
```

![A dot plot of marker genes beside a narrower volcano plot](img/panel_widths.png){ width="700" height="321" }

`widths=[2, 1]` makes the first plot twice as wide as the second. `heights` does the same for
rows. `.size` on a single plot does not set its place in a panel.

## A layout of your own

```python
bars = bp.pl.composition_plot(
    sc,
    groupby="cell_type",
    sample_key="sample",
    group_key="condition",
    donor_key="donor",
    lineages=lineages,
)
figure = bp.panel(
    umap.title(title="Cell types"),
    dots.title(title="Markers"),
    bars.title(title="Composition per donor"),
    design="AB\nCC",  # A and B on top, C across
    legend="bottom",  # one legend for all
)
figure = figure.size(width="page", height=6.5)
figure
```

![A figure of three plots with letters and titles](img/panel.png){ width="700" height="632" }

`bp.panel` also takes:

| Argument | What it does |
| --- | --- |
| `design="AAB\nCC."` | The layout: a letter per plot, `\n` for a new row, a dot for an empty place |
| `ncol=2` | Without a design: two plots per row |
| `letters="A"` | Capital letters, or `None` for none |
| `share="y"` | One y axis per row, or `"x"` for one x axis per column |

## One legend for all

`legend="bottom"` or `legend="right"` writes one legend for the whole panel. Dot sizes and
colour bars stay with their plot.

Give every plot the same `lineages` or `colours`. One name with two colours is an error.

## Size for a journal { #the-right-size }

```python
umap.size(width="column")  # 3.5 inches
figure.size(width="page", height=6.5)  # 7.2
```

`width` can also be a number of inches. `height` is in inches.

The text keeps its size, so a small figure can still be read. A legend that would crowd its
plot moves below it. If a plot in a panel has no room left, an error names it.

## Save to a file { #save-it }

```python
figure.save(path="figure_1.pdf")
```

The ending of the file name sets the format:

| Ending | Use it for |
| --- | --- |
| `.pdf` | Papers. Sharp at any size, and the text can be edited in Illustrator |
| `.svg` | Web pages, Inkscape, Illustrator. `.svgz` is the same, packed |
| `.png` | Slides and Word. It has 450 dpi; `dpi=` sets another |
| `.jxl` | JPEG XL. Often smaller than PNG with the same pixels, but few programs open it. Needs the `jxl` extra |

In a PDF, the dots of a map are one picture, so the file stays small. Text and lines stay
sharp. To edit single dots, draw the map with [`geom="points"`](plots/embeddings.md#geom).

### A file of an exact size

```python
figure.save(
    path="figure_1.pdf", width=10, height=8
)
# one plot
umap.save(
    path="umap.pdf",
    width=10,
    height=8,
    layout="tight",
)
```

`width` and `height` are the inches of the file, title included. `width` also takes
`"column"` or `"page"`.

`layout` lets matplotlib arrange the plot: `"tight"`, `"constrained"` or `"compressed"`.
`"tight"` is for single plots. It cuts off parts of a panel, so there it is an error.

## Move the legend

```python
umap.legend(loc="outside upper center")  # above
# below, in two columns
umap.legend(
    loc="outside lower center", ncols=2
)
umap.legend(loc="outside left center")
umap.legend(loc="outside right center")
umap.legend(loc="lower left")  # inside the axes
```

`.legend` takes a `loc` and the other options of matplotlib's `legend`, such as `ncols` and
`bbox_to_anchor`. A `loc` that starts with `outside` puts the legend beside the plot.

Below or above, the legend folds into as many rows as it needs to fit the plot. `ncols` sets
the most columns.

Colour bars, heatmap legends, and size keys beside another legend stay where they are. A
legend you move stays with its plot in a panel with a shared legend.

## Your own drawing beside a plot

```python
def genes_per_cell(ax):
    genes = sc.obs(filtered=True)["nnz"]
    ax.hist(genes, bins=60, color="#9aa5ab")
    ax.set_xlabel("Genes per cell")
    ax.set_ylabel("Cells")


(umap | genes_per_cell).size(
    width="page", height=3.2
)
```

![A map of the cells beside a histogram](img/panel_own.png){ width="700" height="311" }

A function that draws on a matplotlib axes goes into a panel like any plot. So matplotlib and
seaborn code fits in.

For the colours of the package in your drawing, use these. Each gives a dictionary from name
to colour.

```python
bp.lineage_colours(lineages=lineages)
bp.sample_colours(
    samples=sc.obs(filtered=True)["sample"]
)
```

## A plot in your own figure

Pass an axes of your matplotlib figure as `ax`.

```python
with plt.style.context("bixverse_plots.nature"):
    own, ax = plt.subplots(figsize=(3.5, 3.5))
    bp.pl.volcano_plot(k.res, ax=ax)
    own.savefig("own_axes.png", dpi=200)
```

![A volcano plot on an axes made with matplotlib](img/own_axes.png){ width="490" height="490" }

The `with` line gives the figure the look of this package, so make, draw and save inside it.

Violin, box and feature plots, heatmaps and other plots that can draw several frames have no
`ax`. For those, use a panel.

## Titles and other changes { #small-changes }

- `.title(title="Cell types", subtitle="24,673 cells")`: a title with a grey line under it.
  Break a long one with `\n`.
- `.edit(change=lambda ax: ...)`: changes one plot, also inside a panel.
- `.each(change=lambda ax: ax.set_xlim(0, 5))`: the same change to every plot of a panel.
- `.ax` and `.figure`: the matplotlib objects.

A panel, or a save with a size, draws the plot again. Changes you made by hand on `.ax` are
then lost, so use `.edit` to keep them.

## Reference

::: bixverse_plots.panel
    options:
      heading_level: 3

::: bixverse_plots.Plot
    options:
      heading_level: 3

::: bixverse_plots.Panel
    options:
      heading_level: 3

::: bixverse_plots.lineage_colours
    options:
      heading_level: 3

::: bixverse_plots.sample_colours
    options:
      heading_level: 3
