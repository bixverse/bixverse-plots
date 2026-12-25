# Panels and saving

Several plots in one figure, with letters, as patchwork does in R. Then the file for the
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

Give each plot a name, then join them. `|` or `+` puts them side by side, `/` one above the
other. Every plot gets a place of the same size. A map keeps its square shape, so beside a
wide plot it leaves part of its place empty; `widths` fixes that.

```python
umap = bp.pl.embedding_plot(
    sc, embedding="umap", colour_by="cell_type", lineages=lineages
)
gene = bp.pl.feature_plot(sc, features="LYZ")
umap | gene
```

![A map of the cells beside a map of LYZ](img/panel_basic.png){ width="700" height="319" }

The letters **a** and **b** come by themselves. `a | b | c` is one row of three. Brackets
work as in arithmetic: `(umap | gene) / dots` has two plots above and one below.

## One plot smaller

To give a plot less room, use `bp.panel` with `widths`.

```python
volcano = bp.pl.volcano_plot(k.res)
bp.panel(umap, volcano, widths=[2, 1])
```

![A map of the cells beside a narrower volcano plot](img/panel_widths.png){ width="700" height="321" }

The numbers are shares, as `width_ratios` in matplotlib; `heights` does it for rows.
`.size` on a plot inside a panel does not make its place smaller.

## A layout of your own

`bp.panel` does the same with more control. `design` is a sketch of the figure in text: one
letter for each plot, and `\n` starts a new row.

```python
genes = ["CD3D", "NKG7", "MS4A1", "LYZ"]
dots = bp.pl.dot_plot(
    sc, features=genes, groupby="cell_type", lineages=lineages
)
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

| Argument | Does |
| --- | --- |
| `design="AAB\nCC."` | Sets the layout; a dot leaves a place empty |
| `ncol=2` | Without a design: plots in a row |
| `widths=[2, 1]` | Makes the first column twice as wide as the second; `heights` does it for rows |
| `letters="A"` | Capital letters, or `None` for no letters |
| `legend="bottom"` | One legend for all, or `"right"` |
| `share="y"` | One y axis for each row; `"x"` for one x axis for each column |

A shared legend needs the same colours in every plot. So pass the same `lineages` to all of
them, as here.

## The right size

A journal column is 3.5 inches wide and a page 7.2. `.size(width="column")` and `.size(width="page")`
set the width, and a second number the height in inches.

The plots shrink, but the text keeps its size, so it can still be read. If a plot has no
room left, an error names the plots that lack room. Without `.size`, every place is as large as the largest
plot needs.

## Save it

The ending of the file name sets the format:

```python
figure.save(path="figure_1.pdf")
```

To get a file of an exact size, say it when you save. `width` and `height` are inches, and
a title is included. `layout` hands the arranging to matplotlib: `"tight"`, `"constrained"` or
`"compressed"`. Without it the plot keeps its own layout. `"tight"` is for single plots:
it cuts off parts of a panel, so there it is an error.

```python
figure.save(path="figure_1.pdf", width=10, height=8)
umap.save(path="umap.pdf", width=10, height=8, layout="tight")  # one plot
```

| Ending | Use it for |
| --- | --- |
| `.pdf` | Papers. Sharp at any size, and the text can be edited in Illustrator |
| `.svg` | Web pages, Inkscape, Illustrator. `.svgz` is the same, packed |
| `.png` | Slides and Word. For a journal add `dpi=300` or what it asks for |
| `.jxl` | JPEG XL. Often smaller than PNG with the same pixels, but few programs open it. Needs the `jxl` extra |

In a PDF of a map, the thousands of dots are one picture inside the file, and the text and
lines around them stay sharp. So the file stays small. To edit single dots, draw the map
with [`geom="points"`](plots/embeddings.md#geom).

## Move the legend

`.legend` takes a `loc` and the other options of matplotlib's `legend`, such as `ncols` and
`bbox_to_anchor`. A `loc` that starts with `outside` puts the legend beside the plot:

```python
umap.legend(loc="outside upper center", ncols=4)  # above
umap.legend(loc="outside lower center", ncols=4)  # below
umap.legend(loc="outside left center")
umap.legend(loc="outside right center")
umap.legend(loc="lower left")  # inside the axes
```

Colour bars, keys to sizes beside another legend, and the legends of heatmaps stay where
they are. A legend you move stays with its plot in a panel with a shared legend.

## Your own drawing beside a plot

A function that draws on an axes, the frame of matplotlib, is a plot too. So code from
matplotlib or seaborn fits in.

```python
def genes_per_cell(ax):
    genes = sc.obs(filtered=True)["nnz"]
    ax.hist(genes, bins=60, color="#9aa5ab")
    ax.set_xlabel("Genes per cell")
    ax.set_ylabel("Cells")


(umap | genes_per_cell).size(width="page", height=3.2)
```

![A map of the cells beside a histogram](img/panel_own.png){ width="700" height="311" }

To give your own drawing the colours of the cell types, take them from
`bp.lineage_colours(lineages)`. For the samples there is `bp.sample_colours(obs["sample"])`.
Both give a dictionary from name to colour.

## A plot in your own figure

If you already have a matplotlib figure, pass one of its axes as `ax`. The `with` line gives
the figure the look of this package, so make, draw and save inside it.

```python
with plt.style.context("bixverse_plots.nature"):
    own, ax = plt.subplots(figsize=(3.5, 3.5))
    bp.pl.volcano_plot(k.res, ax=ax)
    own.savefig("own_axes.png", dpi=200)
```

![A volcano plot on an axes made with matplotlib](img/own_axes.png){ width="490" height="490" }

Plots with several frames, such as the feature plot, and the heatmaps have no `ax`. For
those use a panel.

## Small changes

- `.title(title="Cell types", subtitle="24,673 cells")` writes a title and a grey line under it.
- `.each(change=lambda ax: ax.set_xlim(0, 5))` makes the same change to every plot of a panel.
- `.edit(change=lambda ax: ...)` changes one plot, also inside a panel.
- `.ax` and `.figure` give you the objects of matplotlib.

Frames in one row or column line up. Maps and other plots of a fixed shape are the
exception.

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
