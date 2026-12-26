# How every plot works

All 32 plots follow the same few rules. Learn them here on one map and one violin, and you
can use the rest.

## The data

The blood cells from [Your first plot](first_plot.md), with a map. This runs in half a
minute.

```python
import bixverse as bv
import bixverse.embed  # needed for the UMAP
import bixverse_plots as bp
import polars as pl

# 218 MB, the first time only
file = bv.io.download_kang_pbmc()
sc = bv.io.load_h5ad(
    directory="kang", h5_path=file, verbose=0
)
bv.pp.find_hvg(sc, verbose=0)
bv.pp.calculate_pca(sc, no_pcs=30, verbose=0)
bv.graph.find_neighbours(sc, verbose=0)
bv.embed.umap(sc)
```

## One function, one plot

Every plot is a function in `bp.pl`, and its name ends in `_plot`. bixverse has 10 of them
too, in `bixverse.pl`. They have the same names here and take the same first arguments.

First say what to draw from, then what to draw:

```python
bp.pl.feature_plot(sc, features="LYZ")
```

![UMAP coloured by the expression of LYZ](../img/works_feature.png){ width="390" height="297" }

Everything after that has a default. You write such an argument with its name, as in
`ncol=2`, and in any order. At the end of each plot's section, "All arguments" opens the
whole list. In a notebook, `help(bp.pl.feature_plot)` shows the same.

## What to draw from

Most plots take any of these as their first argument:

- the bixverse object, such as `sc`, or a subset of it
- metacells
- a polars table, with one row per cell

The table is there for everything that the object does not know: a column you computed,
cells you filtered, or data from elsewhere. `sc.obs(filtered=True)` gives you the table of
the cells, and `bv.pl.extract_gene_expression` adds genes to it, like `FetchData` in Seurat.

```python
cells = bv.pl.extract_gene_expression(
    sc,
    features=["LYZ"],
    obs_cols=["cell", "stim"],
)
three = [
    "B cells",
    "NK cells",
    "CD14+ Monocytes",
]
some = cells.filter(pl.col("cell").is_in(three))
bp.pl.violin_box_plot(
    some, groupby="cell", variable="LYZ"
)
```

![LYZ in three cell types](../img/works_table.png){ width="360" height="289" }

A pandas table works after `pl.from_pandas(table)`. If your filter leaves no cells, the plot
stops with an error that says so.

Some plots draw the result of an analysis instead, such as the table of a differential
expression test for `volcano_plot`. Their pages say which bixverse function gives it.

## Groups

The argument with the column of the groups does not have the same name everywhere:

| Argument | Plots |
| --- | --- |
| `colour_by` | Maps |
| `groupby` | Violins, box plot, raincloud, dot plot, heatmap, programme scores, composition |
| `sample_key` | Density, mitochondrial share |

You need the names only if you change the order. In the usual order you can leave them out,
as in the examples.

`split_by` cuts each group in two or more, most often by condition:

```python
bp.pl.violin_box_plot(
    some,
    groupby="cell",
    variable="LYZ",
    split_by="stim",
)
```

![LYZ in three cell types, control on the left and stimulated on the right](../img/works_split.png){ width="360" height="250" }

## Order and colours

Without help, groups stand in the order of their names and get the colours in that order. A
plot with fewer groups can then give a group another colour. To fix order and colours for
all plots, write once which cell types belong together:

```python
lineages = {
    "Lymphoid": [
        "CD4 T cells",
        "CD8 T cells",
        "NK cells",
        "B cells",
    ],
    "Myeloid": [
        "CD14+ Monocytes",
        "FCGR3A+ Monocytes",
        "Dendritic cells",
    ],
    "Megakaryocyte": ["Megakaryocytes"],
}
bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="cell",
    lineages=lineages,
)
```

![UMAP with related cell types in shades of one colour](../img/works_lineages.png){ width="650" height="448" }

Each block gets a colour and each cell type in it a shade. Pass the same `lineages` to every
plot, also to those that show only some of the types. There is room for six blocks.

To choose each colour yourself, pass `colours`, a dictionary from group to colour. It is
what `scale_colour_manual(values = ...)` is in ggplot2.

Numbers use a colour scale instead, `cmap`:

- `"viridis"`, the default for most plots, `"cividis"` and `"magma"` go from dark to light.
  All three can be read with colour blindness.
- Values below and above zero, such as fold changes and z-scores, go from blue over a pale
  middle to red. The heatmaps of such values always do. In `embedding_plot`, ask for
  it with `cmap="diverging"`.

## Names

The names in your data are often not those for a paper. You can change them in the plot and
leave the data alone:

- `feature_labels` renames genes: `{"CXCL10": "IP-10"}`
- `metric_labels` renames the axis of a number: `{"nnz": "Genes per cell"}`
- `titles` renames programmes and branches

Genes are in italics, as journals want it. Only the violins, box plots and rainclouds write
a column of your own table upright, since it may not be a gene.

## Change a plot

The function returns a plot object. In a notebook it shows itself when it is the last line
of a cell. Before that nothing is drawn, so you can still change it:

```python
plot = bp.pl.violin_box_plot(
    some, groupby="cell", variable="LYZ"
)
plot = plot.title(
    title="Monocytes make lysozyme",
    subtitle="8 donors",
)
plot = plot.size(width="column", height=3)
plot = plot.each(
    change=lambda ax: ax.set_ylabel(
        "LYZ, log expression"
    )
)
plot
```

![The same violins, smaller, with a title and another axis label](../img/works_changed.png){ width="490" height="464" }

| Call | Does |
| --- | --- |
| `.title(title, subtitle)` | Writes a bold title, and a grey line under it |
| `.size(width, height)` | Sets the size in inches; `"column"` is 3.5 wide, `"page"` 7.2 |
| `.each(change)` | Changes every axes of the plot with matplotlib |
| `.edit(change)` | The same, but your function gets all axes at once |
| `.legend(loc="outside lower center")` | Moves the legend, here below the plot in rows |
| `.save(path="plot.pdf", width=10, height=8)` | Writes a file, at that size in inches if you give one |

All but `.save` give you a new plot and leave the old one as it was. That is why the lines
above begin with `plot =`.

`lambda ax: ...` is a small function without a name. It gets the axes, matplotlib's word for
one frame and all that is in it. Whatever matplotlib can do to an axes works here, such as
`ax.set_ylim(0, 8)` or `ax.axhline(2)`. The heatmaps are drawn by another package, Marsilea,
and `.each` leaves them alone.

## Put plots together

`a | b` puts two plots side by side and `a / b` one above the other, as in patchwork:

```python
umap = bp.pl.embedding_plot(
    sc,
    embedding="umap",
    colour_by="cell",
    lineages=lineages,
)
gene = bp.pl.feature_plot(sc, features="LYZ")
umap | gene
```

![The map of cell types beside the map of LYZ](../img/works_panel.png){ width="700" height="268" }

Every plot gets a place of the same size, but a map gets no wider place than it can fill.
[Panels and saving](../panels.md) shows how to make one smaller, share a legend and lay out more plots.
