# Variable genes and PCA

Two checks between the counts and the map: which genes go into it, and how many principal
components.

<div class="thumbs" markdown>

- [![](../img/thumb/hvg_plot.svg) Variable genes](#hvg_plot)
- [How many components](#components)

</div>

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, untreated and treated with interferon beta. `data.py` is on the
[Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp
import numpy as np

from data import kang

sc = kang().sc
```

</details>

## Variable genes { #hvg_plot }

Which genes differ most between cells? The PCA, and with it the map and the clusters, sees
only these. Like `VariableFeaturePlot` in Seurat.

```python
bp.pl.hvg_plot(sc)
```

![Mean against variance of every gene, the selected ones coloured and ten named](../img/basic_hvg.png){ width="410" height="311" }

### How to read it

- Each dot is a gene.
- Left to right is how much of it there is: the mean count per cell, on a log scale.
- Up is how much it varies between cells, compared with other genes of the same mean. 1 is
  as much as expected, 10 is ten times that. Without this correction, genes with high counts
  would always win.
- The coloured genes were selected, 2,000 of 13,761 here. The rest is grey.
- The names are the ten genes that vary most.

Read the names. *HBB*, *HBA1* and *HBA2* are haemoglobin, from a few red blood cells among
the others. The chemokines *CCL3*, *CCL4*, *CCL7* and *CCL8* come from monocytes.

### Go further

#### More names, or none

```python
bp.pl.hvg_plot(sc, n_genes=20)
```

![The same plot with 20 names](../img/hvg_names.png){ width="410" height="311" }

To select more or fewer genes, change `bv.pp.find_hvg(sc, hvg_no=2000)`. The plot only shows
what was selected.

??? info "All arguments of `hvg_plot`"

    ::: bixverse_plots.pl.hvg_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## How many components { #components }

How many principal components do I need? This is `ElbowPlot` in Seurat. It is one line in
matplotlib, so there is no function for it. `bp.panel` gives your drawing the look of this
package.

```python
spread = sc.cache.pca_singular_vals
cells = len(sc.cache.pca_factors)
spread = spread / np.sqrt(cells - 1)


def elbow(ax):
    number = range(1, len(spread) + 1)
    ax.plot(
        number, spread, "o-", color="#33383b"
    )
    ax.set_ylim(0)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Standard deviation")


bp.panel(elbow, letters=None).size(
    width=2.4, height=1.8
)
```

![Standard deviation of 30 principal components, falling and then flat](../img/basic_elbow.png){ width="340" height="255" }

- Each dot is a principal component, a mix of genes that go up and down together. The first
  holds the most variation between cells, the second the next most, and so on.
- The height is the standard deviation of the cells along that component.
- Look for the elbow, the place where the curve turns flat. Components after it differ
  little from each other and are mostly noise.

Here the curve falls until about 10 and is nearly flat after 20. Anything from 15 to 30 is a
sensible choice. When in doubt take more: a few extra components cost little, but a rare
cell type can sit in a late one. To use fewer, pass the number to
`bv.graph.find_neighbours(sc, no_embd_to_use=15)`.
