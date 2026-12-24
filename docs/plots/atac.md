# ATAC

ATAC-seq cuts the DNA where it is open and reads the pieces. Three plots check whether the
library is good, and the fourth joins open DNA to the expression of a gene.

<div class="thumbs" markdown>

- [![](../img/thumb/fragment_length_plot.svg) Fragment length](#fragment_length_plot)
- [![](../img/thumb/tss_profile_plot.svg) TSS profile](#tss_profile_plot)
- [![](../img/thumb/lsi_depth_plot.svg) LSI and depth](#lsi_depth_plot)
- [![](../img/thumb/peak_to_gene_plot.svg) Peaks and a gene](#peak_to_gene_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

3,000 blood cells from 10x Genomics, with ATAC and RNA from the same cells. `data.py` is on
the [Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp

from data import multiome, multiome_links

m = multiome()

# every peak near LYZ, linked to it or not
links = multiome_links()
```

</details>

## Fragment length { #fragment_length_plot }

Did the ATAC-seq work? DNA is wound around nucleosomes, 147 base pairs (bp) each, and the
enzyme cuts between them. So the pieces should come in steps.

### Basic

```python
bp.pl.fragment_length_plot(m.lengths)
```

![Distribution of fragment lengths, highest below 147 bp](../img/basic_fragment_length.png){ width="490" height="308" }

`m.lengths` is the second table that `bv.atac.fragment_profiles` gives.

### How to read it

- To the right are longer pieces of DNA. The higher the line, the more pieces have that
  length.
- "free" is DNA without a nucleosome, shorter than 147 bp. "mono" went around one nucleosome
  and "di" around two.
- The percentage is the share of all pieces in that region: 51% are free here.

A good library has its highest peak in "free" and a lower one in "mono", as this one has. If
the first peak is missing, the DNA was not open or was cut too little.

### Go further

#### See the small peaks too

`log_scale=True` takes the logarithm of the y axis. The second and third nucleosome then
show as well.

```python
bp.pl.fragment_length_plot(
    m.lengths, log_scale=True
)
```

![The same fragment lengths on a log axis](../img/fragment_length_log.png){ width="490" height="308" }

??? info "All arguments of `fragment_length_plot`"

    ::: bixverse_plots.pl.fragment_length_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## TSS profile { #tss_profile_plot }

Are the cuts where they should be? The start of an active gene, its transcription start site
(TSS), is open. So the cuts should pile up there.

### Basic

```python
bp.pl.tss_profile_plot(m.tss)
```

![Cuts around the transcription start sites with a sharp peak](../img/basic_tss_profile.png){ width="490" height="308" }

`m.tss` is the first table that `bv.atac.fragment_profiles` gives.

### How to read it

- 0 on the x axis is the start of a gene, here of all genes together. Left is before the
  gene, right is inside it.
- The height is the number of cuts compared with the edges of the plot, where little should
  happen: 1 is no more than there.
- The number printed is the top of the peak. Here it is 39.6 times the background.
- The small second bump on the right is usual. It lies between two nucleosomes of the gene.

A sharp, high peak means a clean library. A low, flat one means that the enzyme cut
everywhere.

This number is for the whole library. The value per cell, `atac_tss_enrichment` from
`bv.atac.fragment_qc`, is computed in another way, so do not take a cutoff for cells from
this plot.

??? info "All arguments of `tss_profile_plot`"

    ::: bixverse_plots.pl.tss_profile_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## LSI and depth { #lsi_depth_plot }

Which components should I leave out? LSI is for ATAC what PCA is for RNA. Its first
component often only says how many fragments a cell has.

### Basic

```python
bp.pl.lsi_depth_plot(m.depth)
```

![Correlation of the LSI components with the depth, the first one high](../img/basic_lsi_depth.png){ width="460" height="307" }

`m.depth` is the result of `bv.atac.get_lsi_depth_cor(sc)`.

### How to read it

- Each dot is a component, from the first to the last.
- The height is its correlation with the depth, the number of fragments of each cell. 1 and
  -1 mean that it measures nothing but depth, and 0 that it has nothing to do with it.
- The dashed lines are the cutoffs, at 0.75 and -0.75. A component beyond them is red.
- A hollow dot was left out when the map was made.

Here the first component is red and hollow: it follows the depth, and it was left out. That
is what you want to see. Component 5 comes close to the cutoff and stayed in. `threshold`
moves the cutoff.

??? info "All arguments of `lsi_depth_plot`"

    ::: bixverse_plots.pl.lsi_depth_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Peaks and a gene { #peak_to_gene_plot }

Which open places near a gene go with its expression? They may be its switches.

### Basic

```python
bp.pl.peak_to_gene_plot(links, "LYZ")
```

![Peaks around LYZ, each a stem with its correlation](../img/basic_peak_to_gene.png){ width="640" height="285" }

`links` is the result of `bv.atac.peak_to_gene`. Run it with `fdr=None`, or the peaks that
are not linked are missing.

### How to read it

- Each stem is a peak, a place where the DNA is open in some cells.
- The x axis is its distance to the start of the gene.
- The height is the correlation: above zero the peak is open in cells with much *LYZ*, below
  zero in cells with little.
- Red and blue stems have an FDR below 0.05, grey ones do not. The line at the top counts
  them.

A linked peak goes together with the gene. That does not prove that it controls it.

### Go further

#### Name the strongest peaks

`n_labels` writes the position of the peaks with the lowest FDR, which you can paste into a
genome browser.

```python
bp.pl.peak_to_gene_plot(
    links, "LYZ", n_labels=3
)
```

![The three strongest peaks of LYZ with their positions](../img/peak_to_gene_labels.png){ width="640" height="285" }

??? info "All arguments of `peak_to_gene_plot`"

    ::: bixverse_plots.pl.peak_to_gene_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
