# Gene programmes

A programme is a set of genes that go up and down together, such as the genes that answer to
interferon. A cell can use several at once, which a cluster cannot show. NMF (non-negative
matrix factorisation) finds them. It gives each gene a weight in each programme, and each
cell a score for each programme. Papers and bixverse call this score the usage.

<div class="thumbs" markdown>

- [![](../img/thumb/program_plot.svg) Top genes](#program_plot)
- [![](../img/thumb/feature_plot.svg) Score on the map](#score_map)
- [![](../img/thumb/nmf_usage_plot.svg) Score by cell](#nmf_usage_plot)
- [![](../img/thumb/program_heatmap_plot.svg) Weights](#program_heatmap_plot)
- [![](../img/thumb/program_similarity_plot.svg) Similarity](#program_similarity_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

Blood cells of eight donors, untreated and treated with interferon beta. `data.py` is on the
[Data](../data.md) page. Run this block once, then the others from top to bottom.

```python
import bixverse as bv
import bixverse_plots as bp
import polars as pl

from data import (
    kang,
    kang_programmes,
    kang_sweep,
)

k = kang()
sc = k.sc  # the bixverse object, 24,673 cells

res = k.nmf  # six programmes
# a row per gene, a column per programme
weights = bv.nmf.get_w(res)

# related types: sets their order and colours
lineages = {
    "T and NK": ["CD4 T", "CD8 T", "NK"],
    "B": ["B cell"],
    "Myeloid": ["CD14 mono", "CD16 mono", "DC"],
    "Megakaryocyte": ["Megakaryocyte"],
}
```

</details>

## Number of programmes { #k }

How many programmes should I ask for? NMF does not say. So run it with several numbers and
compare. Two lines in matplotlib show the result.

```python
# bv.nmf.nmf_k_sweep(sc, range(4, 13), n_runs=10)
sweep = kang_sweep()


def curve(column, name):
    def draw(ax):
        table = sweep.frame.sort("k")
        ax.axvline(6, color="#d5d5d0")
        ax.plot(
            table["k"],
            table[column],
            "o-",
            color="#33383b",
        )
        ax.set_xticks(table["k"])
        ax.set_xlabel("Programmes (k)")
        ax.set_ylabel(name)

    return draw


bp.panel(
    curve(column="stability", name="Stability"),
    curve(
        column="best_error",
        name="Relative error",
    ),
    ncol=1,
    share="x",
    letters=None,
).size(width=2.4, height=2.5)
```

![Stability and error for 4 to 12 programmes](../img/basic_nmf_k_sweep.png){ width="340" height="354" }

- k, on the x axis, is the number of programmes. The grey line is the k we take, 6.
- **Stability**, the upper curve: ten runs with different random starts should find the same
  programmes. 1 is perfect agreement.
- **Error**, the lower curve: how far the programmes are from the counts. It always falls
  with more programmes, so the lowest error is not the goal.

Take a k that is stable, at a place where the error still falls. The most stable k is a good
start, not the only right answer.

## Top genes { #program_plot }

What is each programme about?

```python
bp.pl.program_plot(weights)
```

![Top ten genes of six programmes](../img/basic_program.png){ width="700" height="527" }

The weights come from `bv.nmf.consensus_nmf(sc, k=6, n_runs=10)` and `bv.nmf.get_w`.

### How to read it

- Each box is a programme with its ten genes of the highest weight, the highest on top.
- The longer the line, the more the gene belongs to the programme. The unit means nothing,
  so compare genes within a box.
- A grey name with an open dot is among the top genes of more than one programme. It does
  not help to tell them apart.

Read the names, not the lengths. Programme 2 has *ISG15*, *IFI6* and *ISG20*: the answer to
interferon.

### Go further

#### Do the runs agree?

NMF ran ten times. The silhouette says how alike the ten versions of a programme are. Near 1
they agree. A programme with a low value may not come back next time: here that is programme
6, with 0.62.

```python
runs = res.clusters.drop_nulls("cluster")
agree = runs.group_by("cluster").agg(
    pl.col("silhouette").mean()
)
values = agree.sort("cluster")["silhouette"]
# the first column is the gene
names = weights.columns[1:]
bp.pl.program_plot(
    weights,
    silhouette=dict(zip(names, values)),
)
```

![Top genes with the silhouette of every programme](../img/program_silhouette.png){ width="700" height="553" }

??? info "All arguments of `program_plot`"

    ::: bixverse_plots.pl.program_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Score on the map { #score_map }

Where are the programmes used? The [gene map](embeddings.md#feature_plot) draws any number
from zero up. Give it a table with the place of every cell and a column per programme.

```python
umap = bv.pl.extract_embedding_data(
    sc, embedding="umap", obs_cols=["cell_idx"]
)
cells = umap.join(
    bv.nmf.get_data(res), on="cell_idx"
)
bp.pl.feature_plot(
    cells,
    features=weights.columns[1:],
    value="score",
    cmap="magma_r",
)
```

![Score of six programmes on the UMAP](../img/basic_nmf_embedding.png){ width="700" height="507" }

- There is one map per programme.
- Pale cells score low, dark ones high. Grey ones do not use the programme at all.
- Every map has its own scale. For one scale over all maps add `scale_mode="shared"`.

## Score by cell { #nmf_usage_plot }

Which programmes make up the cells of each type?

```python
bp.pl.nmf_usage_plot(
    sc, usage=res, groupby="cell_type"
)
```

![Stacked scores of six programmes in cells of every type](../img/basic_nmf_usage.png){ width="700" height="311" }

### How to read it

- Each thin column is one cell, and each colour a programme.
- A column is always full. The colours are the shares of the programmes in the
  total score of that cell.
- At most 200 cells of a type are drawn, taken at random. Every type here has more, so all
  are equally wide: the width does not say how many cells there are.

A type with one colour uses one programme. Inside a type the cells are sorted by the
programme that is largest there, so a sloping edge means that the cells differ in their mix.
Some CD14 monocytes are mostly programme 1, others mostly programmes 6 and 2. The plot does
not say which cells are treated. The next one does.

### Go further

#### The key under the bars

Long names of programmes make the key wide. `.legend` puts it under the bars, in as many
rows as the width needs, programme 1 first.

```python
bp.pl.nmf_usage_plot(
    sc, usage=res, groupby="cell_type"
).legend(loc="outside lower center")
```

#### One column per sample

The score is one number per cell, so the plots for genes can draw it. Here the
[heatmap](expression.md#heatmap_plot) takes the mean of every sample.

```python
obs = sc.obs(filtered=True).select(
    "cell_idx",
    "cell_type",
    "sample",
    "condition",
)
scores = obs.join(
    bv.nmf.get_data(res), on="cell_idx"
)
names = {
    f"comp_0{i}": f"Programme {i}"
    for i in range(1, 7)
}
bp.pl.heatmap_plot(
    x=scores.drop("cell_idx"),
    features=list(names),
    groupby="cell_type",
    feature_labels=names,
    sample_key="sample",
    annotation_key="condition",
    lineages=lineages,
)
```

![Mean score of six programmes in every sample](../img/nmf_usage_samples.png){ width="700" height="210" }

Programme 2 is higher in the treated samples of every cell type. In CD14 monocytes,
programme 1 is high in the untreated samples and programme 6 in the treated ones.

??? info "All arguments of `nmf_usage_plot`"

    ::: bixverse_plots.pl.nmf_usage_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Weights { #program_heatmap_plot }

Does a gene belong to one programme or to several? It needs the `heatmap` extra, see
[Install](../learn/first_plot.md#install).

```python
bp.pl.program_heatmap_plot(weights)
```

![Weight of the top genes in every programme](../img/basic_program_heatmap.png){ width="700" height="193" }

### How to read it

- Each row is a programme and each column a gene.
- The colour is the weight, compared with the highest weight of that gene. So each gene is
  black in the programme it belongs to most.
- A gene that is dark in one row belongs to that programme alone, such as *ISG15*. One that
  is dark in most rows, such as *FTL*, does not help to tell programmes apart.

??? info "All arguments of `program_heatmap_plot`"

    ::: bixverse_plots.pl.program_heatmap_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Similarity { #program_similarity_plot }

Do the same programmes come back in every sample? Here NMF ran on each of the 16 samples by
itself, with six programmes each. That gives 96. It needs the `heatmap` extra.

```python
# one column per programme: "101 ctrl_01", ...
every = kang_programmes()
bp.pl.program_similarity_plot(every, grouping=8)
```

![Similarity of 96 programmes from 16 samples in eight blocks](../img/basic_program_similarity.png){ width="700" height="436" }

### How to read it

- Rows and columns are the same 96 programmes.
- The darker a square, the more top genes the two programmes share. The number behind the
  colour is the Jaccard index: the genes in both, divided by the genes in either.
- A dark block is a programme that was found again and again, a meta-programme (MP). The
  names beside it are the genes that set it apart.
- `8` is the number of blocks to cut. You choose it.

### Go further

#### In how many samples?

A large block can still come from one donor. `samples` counts them, and `annotation` adds a
strip with the condition.

```python
names = every.columns[1:]
sample_of = {
    p: p.rsplit("_", 1)[0] for p in names
}
condition = {
    p: s.split()[1]
    for p, s in sample_of.items()
}
bp.pl.program_similarity_plot(
    every,
    grouping=8,
    annotation=condition,
    annotation_title="Condition",
    samples=sample_of,
)
```

![The same blocks with the number of samples of each](../img/program_similarity_samples.png){ width="700" height="395" }

MP3, genes of monocytes, came back in all 16 samples. MP5, the answer to interferon, was
found in 8, and the strip shows that these are the treated ones. MP1, the genes of
haemoglobin, was found in 2 samples only.

??? info "All arguments of `program_similarity_plot`"

    ::: bixverse_plots.pl.program_similarity_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
