# Your first plot

At the end of this page you have a map of 28,896 blood cells, you have changed one thing
about it and you have saved it to a file. Paste the blocks in order into a notebook (Jupyter
or VS Code).

The code takes less than a minute. The data is a download of 218 MB, once.

## Install

```bash
pip install "bixverse[embed]"
pip install "bixverse-plots[heatmap] @ git+https://github.com/bixverse/bixverse-plots"
```

You need Python 3.11 or newer. bixverse does the computing and bixverse-plots draws the
result. `embed` adds the UMAP and `heatmap` the package that draws the heatmaps. If you have
matplotlib older than 3.10 or SciPy older than 1.15, pip updates them.

## Load the data

```python
import bixverse as bv
import bixverse.embed  # needed for the UMAP
import bixverse_plots as bp

file = bv.io.download_kang_pbmc()
sc = bv.io.load_h5ad(
    directory="kang", h5_path=file, verbose=0
)
```

These are immune cells from the blood of eight people ([Kang et al.
2018](https://doi.org/10.1038/nbt.4042)). Half of the cells of each person were treated with
interferon beta, a signal that tells cells a virus is near. The other half are the control.

`sc` is the experiment, as a Seurat object is in R. The counts stay on disk, in a new folder
`kang`. Cells with fewer than 100 genes or 250 counts are left out while loading, which
leaves 28,896 of 29,065.

Every cell has a row in a table called `obs`, the `meta.data` of Seurat. Three of its
columns came with the file:

| Column | What it says | Values |
| --- | --- | --- |
| `cell` | The cell type the authors gave | `B cells`, `NK cells`, ... |
| `stim` | Control or treated | `ctrl`, `stim` |
| `ind` | The donor | `101`, `107`, ... |

## Make a map

A UMAP places cells with similar expression close to each other. Four steps lead to it, the
same four as in Seurat, whose names are in the comments:

```python
# FindVariableFeatures
bv.pp.find_hvg(sc, verbose=0)
# RunPCA, with 30 components
bv.pp.calculate_pca(sc, no_pcs=30, verbose=0)
# FindNeighbors
bv.graph.find_neighbours(sc, verbose=0)
# RunUMAP
bv.embed.umap(sc)
```

## Draw it

```python
bp.pl.embedding_plot(
    sc, embedding="umap", colour_by="cell"
)
```

![UMAP of 28,896 cells coloured by cell type](../img/first_types.png){ width="650" height="448" }

The three arguments are the data, the map and the column of `obs` that colours the cells. In
a notebook the plot shows itself. In a script, add `.save(path="umap.png")`.

How to read it:

- Every dot is a cell. The grey line at the top counts them.
- The colour is the cell type, and the number in brackets is how many cells have it.
- Dots that are close have similar expression. How far apart two islands are, and how large
  they are, says little.
- The axes have no numbers, because the units of a UMAP mean nothing.

Most cell types appear twice, once at the top and once at the bottom. Why?

## Change one thing

Colour the same map by treatment:

```python
bp.pl.embedding_plot(
    sc, embedding="umap", colour_by="stim"
)
```

![The same UMAP coloured by control and stimulated](../img/first_stim.png){ width="570" height="448" }

One half of the map is control and the other half is treated. Interferon changes so many
genes that a treated T cell no longer sits beside a control T cell. The two halves were also
separate experiments in the lab, so a part of the gap can be technical. [A whole
analysis](whole_analysis.md) takes that gap out.

## Colour it by a gene

```python
bp.pl.feature_plot(sc, features="ISG15")
```

![UMAP coloured by the expression of ISG15](../img/first_gene.png){ width="390" height="297" }

*ISG15* is a gene that interferon switches on. Grey cells have no count of it, and yellow
cells have the most. The treated half is green and yellow. The control half is grey with
some dark blue.

## Save it

Give the plot a name, then add a title and save:

```python
plot = bp.pl.embedding_plot(
    sc, embedding="umap", colour_by="cell"
)
plot = plot.title(
    title="Blood cells of eight donors"
)
plot.save(path="umap.pdf")  # for a paper
plot.save(path="umap.png")  # for slides
```

The ending of the file name sets the format. The text in the PDF can still be edited in
Illustrator.

## Come back tomorrow

```python
bv.io.save(sc)
```

This writes the PCA and the UMAP into the folder too.

Next time, one line opens it again, with the map:

```python
sc = bv.io.load_existing(directory="kang")
```

## Where to go next

- [How every plot works](how_it_works.md) explains the arguments that all plots share.
- [A whole analysis in figures](whole_analysis.md) goes from these counts to a finished
  figure.
- [Which plot do I need?](which_plot.md) starts from your question.
