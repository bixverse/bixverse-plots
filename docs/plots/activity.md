# Transcription factor activity

Which transcription factors are at work? The RNA of a factor says little about that, so its
activity is estimated from the genes that it controls. These plots draw such scores.

<div class="thumbs" markdown>

- [![](../img/thumb/activity_heatmap_plot.svg) Activity by contrast](#activity_heatmap_plot)
- [![](../img/thumb/bar_plot.svg) Strongest factors](#bar_plot)
- [![](../img/thumb/activity_target_plot.svg) Genes behind a score](#activity_target_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, treated with interferon beta against untreated. The network that
says which factor controls which gene is
[CollecTRI](https://doi.org/10.1093/nar/gkad841). `data.py` is on the [Data](../data.md)
page. Run this block once, then the others from top to bottom.

```python
import bixverse_plots as bp

from data import kang_activity

k = kang_activity()

scores = k.scores  # a row per factor and cell type
targets = k.targets  # a row per factor and target gene
cells = k.cells  # a row per cell
```

The scores come from a univariate linear model (ULM): a t value that is high when the targets
of a factor rise more than other genes. For single cells that is
`bixverse.pathways.lm_activity`. For the contrasts, `data.py` tests every gene with edgeR and
fits the same model on the z values.

</details>

## Activity by contrast { #activity_heatmap_plot }

Which factors respond, and in which cell types? It needs the `heatmap` extra, see
[Install](../learn/first_plot.md#install).

### Basic

```python
bp.pl.activity_heatmap_plot(
    scores, contrast="cell_type", score="score"
)
```

![Heatmap of 20 transcription factors in eight cell types](../img/basic_activity_heatmap.png){ width="350" height="498" }

### How to read it

- Each row is a transcription factor and each column a contrast: here one cell type, treated
  against untreated.
- Red is a score above zero: the genes that the factor activates went up more than other
  genes. Blue is the opposite, as for MYC. Pale is close to zero.
- The factors are the 20 with the largest score in any column, the highest mean on top. STAT1,
  STAT2 and the IRFs lead, the factors through which interferon acts.
- A cross means no score, not a score of zero. Here fewer than five targets were measured.
  The mean of a factor leaves these out.

Scores depend on the number of genes that were tested, so compare factors within a column
before you compare columns. The colour is not a p-value.

### Go further

#### Choose the factors

They are drawn in the order you give.

```python
bp.pl.activity_heatmap_plot(
    scores,
    ["STAT1", "STAT2", "IRF9", "NFKB1", "MYC"],
    contrast="cell_type",
    score="score",
)
```

![The heatmap with five chosen factors](../img/activity_chosen.png){ width="350" height="180" }

??? info "All arguments of `activity_heatmap_plot`"

    ::: bixverse_plots.pl.activity_heatmap_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Strongest factors { #bar_plot }

Which factors stand out in one comparison?

### Basic

```python
monocytes = scores.filter(cell_type="CD14 mono")
bp.pl.bar_plot(monocytes, score="score")
```

![Bars of the ten strongest transcription factors each way](../img/basic_enrichment.png){ width="350" height="585" }

### How to read it

- Each bar is a transcription factor and its length the score. Red is above zero, blue below.
- The ten strongest each way are shown, the highest on top. `n_terms` changes that.
- STAT1, IRF1, STAT2 and IRF9 lead: they carry the signal of interferon.
- The blue bars are much shorter. The ten strongest are drawn even when they are weak, so look
  at the axis before you name one.

??? info "All arguments of `bar_plot`"

    ::: bixverse_plots.pl.bar_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Genes behind a score { #activity_target_plot }

Do many genes agree on a score, or does one of them drive it? Look at this before you trust a
factor.

### Basic

```python
stat1 = targets.filter(source="STAT1")
bp.pl.activity_target_plot(stat1)
```

![The targets of STAT1, ranked](../img/basic_target.png){ width="440" height="330" }

### How to read it

- Each dot is a target gene of the factor, ranked from left to right.
- The height is the change of the gene, a z value, times its weight in the network: 1 for an
  activated gene and -1 for a repressed one.
- Red genes changed as expected of an active factor and blue ones the other way.
- A hollow triangle is a repressed gene. It is red when it went down.
- The colours compare a gene with no change, the score compares it with all other genes. So
  a red gene close to zero can still lower the score.

Many targets of STAT1 stand far above zero, so no single gene makes this score.

### Go further

#### A score that rests on few genes

```python
sin3a = targets.filter(source="SIN3A")
bp.pl.activity_target_plot(sin3a).title("SIN3A")
```

![The six targets of SIN3A](../img/target_few.png){ width="440" height="356" }

SIN3A has a score above zero in all five cell types that have one. But only six targets were
measured, and three of them, IFITM1 to IFITM3, are one family of interferon genes. Without
them the score falls from 2.5 to 0.1. Treat such a score as a hint.

??? info "All arguments of `activity_target_plot`"

    ::: bixverse_plots.pl.activity_target_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Activity on the map

A score per cell is a column like any other, so
[`embedding_plot`](embeddings.md#embedding_plot) draws it. `cmap="diverging"` puts grey at
zero.

```python
bp.pl.embedding_plot(
    cells, "umap", "STAT1 activity", cmap="diverging"
)
```

![The activity of STAT1 in every cell](../img/activity_map.png){ width="620" height="597" }

## Activity in a volcano plot

[`volcano_plot`](differential.md#volcano_plot) and
[`deg_heatmap_plot`](differential.md#deg_heatmap_plot) take scores as well. With
`kind="activity"` they say score instead of fold change, and do not set the names in italics.

The p-values of such models are often too small, because the targets of a factor are not
independent of each other. Rank factors by their score, and do not read the FDR as proof.
