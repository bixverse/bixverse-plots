# Quality control

Which cells are broken, empty or two at once? Look at each sample by itself, because samples
differ in how deeply they were sequenced.

<div class="thumbs" markdown>

- [![](../img/thumb/density_plot.svg) Density by sample](#density_plot)
- [![](../img/thumb/joint_plot.svg) Counts and genes](#joint_plot)
- [![](../img/thumb/mito_plot.svg) Mitochondrial share](#mito_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, untreated and treated with interferon beta. `data.py` is on the
[Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse as bv
import bixverse_plots as bp
import polars as pl

from data import kang, pbmc_mito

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

# other blood cells, with mitochondrial genes
pbmc = pbmc_mito()
```

</details>

In `obs`, `nnz` is the number of genes found in a cell and `lib_size` its number of counts.
bixverse writes both while loading.

## Density by sample { #density_plot }

Do the samples look alike, and which cells lie far from the rest?

### Basic

```python
bp.pl.density_plot(four, "sample", "nnz")
```

![Genes per cell in four samples, with cutoffs](../img/basic_density.png){ width="490" height="320" }

### How to read it

- Each hill is a sample. It is high where many cells are. Every hill has the same height, so
  read the number of cells from the column on the right.
- The white line is the median cell.
- The tall red lines are the cutoffs of that sample. They stand three median absolute
  deviations (MAD) from the median. The MAD is like a standard deviation that a few extreme
  cells cannot move.
- Each short red dash below a hill is one cell beyond a cutoff. The red column counts them.
- The x axis is logarithmic.

These four samples are fine: their hills lie above each other, and at most six cells are
flagged. A second hump on the right is usual in blood, since monocytes have more genes than
T cells.

Nothing is removed. The plot shows what would be.

### Go further

#### Stricter cutoffs, one side only

`threshold` is the number of MADs, and `direction="below"` flags only cells with too few
genes.

```python
bp.pl.density_plot(
    four,
    "sample",
    "nnz",
    threshold=2,
    direction="below",
)
```

![The same samples with one stricter cutoff on the left](../img/density_below.png){ width="490" height="320" }

The name of 101 ctrl is now red. That is a check of the samples, not the cells: its median,
534 genes, lies more than two MADs below the others, which have 541 to 546. Among only four
samples that happens easily, and the hills show that nothing is wrong.

??? info "All arguments of `density_plot`"

    ::: bixverse_plots.pl.density_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Counts and genes { #joint_plot }

Do cells with more counts also have more genes? They should. Like `FeatureScatter(object,
"nCount_RNA", "nFeature_RNA")` in Seurat.

### Basic

```python
bp.pl.joint_plot(sc)
```

![Genes against counts per cell in hexagons](../img/basic_joint.png){ width="420" height="364" }

### How to read it

- To the right are cells with more counts, upwards cells with more genes. Both axes are
  logarithmic. UMIs are the counts: each one stands for one RNA molecule.
- Cells are counted in small hexagons. Yellow hexagons hold more than 100 cells, dark ones a
  few.
- The grey hills at the edges show each of the two numbers by itself.
- Healthy cells lie on one band from the bottom left to the top right.

Below the band is a second, small cloud: many counts, but fewer than 200 genes. 110 of these
111 cells have haemoglobin (*HBB*). They are red blood cells, which make little else.

### Go further

#### Show the flagged cells

Give the plot the result of `bv.qc.run_cell_qc`, here run on all 16 samples. Hexagons in
which most cells are flagged get a red outline.

```python
bp.pl.joint_plot(k.qc)
```

![The same plot with flagged hexagons outlined in red](../img/joint_qc.png){ width="420" height="364" }

The check catches the red blood cells and the cells with the most counts.

??? info "All arguments of `joint_plot`"

    ::: bixverse_plots.pl.joint_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Mitochondrial share { #mito_plot }

Which cells are dying? A broken cell loses its RNA, but not its mitochondria, so the share
of mitochondrial counts goes up while the number of genes goes down.

The data above has no mitochondrial genes. These are blood cells from 10x Genomics, before
any quality filter.

### Basic

```python
two = pbmc.filter(
    pl.col("sample") != "Multiome 3k"
)
bp.pl.mito_plot(two, "sample")
```

![Mitochondrial share against genes per cell in two samples](../img/basic_mito.png){ width="520" height="274" }

The share is in the column `mito`, where `bv.qc.gene_set_proportions(sc, {"mito":
mito_genes})` writes it.

### How to read it

- To the right are cells with more genes, upwards cells with a larger mitochondrial share.
- The dashed line is the cutoff of that sample, three MADs above its median. The hexagons
  above it are red, and the grey line under the name counts the cells: 92 of 2,700 above
  4.4%.
- Dying cells are at the top left: few genes, large share.
- The other colours say how many cells are in a hexagon.
- The bars at the right count the cells along the share.
- The steps of the axis get narrower upwards, a square root scale. It gives the low values,
  where most cells are, more room.

### Go further

#### A sample that is different

Each sample gets its own cutoff. The third one holds nuclei, prepared in another way, and
here it has a much larger share than the other two. Their cutoff would throw most of it
away.

```python
bp.pl.mito_plot(pbmc, "sample")
```

![Three samples, each with its own cutoff](../img/mito.png){ width="700" height="246" }

#### One cutoff for all

```python
bp.pl.mito_plot(
    two, "sample", hard_threshold=0.05
)
```

![Two samples with the same cutoff at 5%](../img/mito_hard.png){ width="520" height="274" }

??? info "All arguments of `mito_plot`"

    ::: bixverse_plots.pl.mito_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Cutoffs on any distribution { #raincloud_plot }

The violin, the box plot, the violin with a box and the raincloud all take the result of
`bv.qc.run_cell_qc`. They then draw the cutoffs as dashed red lines and count the flagged
cells in red.

```python
numbers = {
    "log10_lib_size": four["lib_size"].log10(),
    "log10_nnz": four["nnz"].log10(),
}
qc = bv.qc.run_cell_qc(
    numbers,
    four["cell_idx"].to_numpy(),
    groups=four["sample"].to_list(),
)
bp.pl.raincloud_plot(qc)
```

![Rainclouds of counts and genes per cell with cutoffs](../img/raincloud_qc.png){ width="700" height="211" }

`groups` has to be the sample, not the cell type: cell types differ in how many genes they
use. For one of the two numbers add `variable="log10_nnz"`.

`qc.combined` is `True` for each cell that is flagged by any number. To drop those cells,
pass the others to the object:

```python
good = qc.cell_idx[~qc.combined]
```

`sc.set_cells_to_keep(good)` then keeps only these.
