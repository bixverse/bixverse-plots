# Trajectories

Cells of the bone marrow turn into blood cells step by step. These plots show in which order
that happens and where the paths part.

<div class="thumbs" markdown>

- [![](../img/thumb/trajectory_plot.svg) Branches](#trajectory_plot)
- [![](../img/thumb/feature_plot.svg) Fate on the map](#fate_map)
- [![](../img/thumb/gene_trend_plot.svg) Gene trends](#gene_trend_plot)
- [![](../img/thumb/gene_trend_heatmap_plot.svg) Heatmap of trends](#gene_trend_heatmap_plot)

</div>

<details markdown>
<summary>The data on this page</summary>

4,142 young cells of the bone marrow. `data.py` is on the [Data](../data.md) page. Run this
block once, then the others from top to bottom.

```python
import bixverse as bv
import bixverse_plots as bp
import polars as pl

from data import marrow

m = marrow()
fate = m.fate  # from bv.traj.run_palantir
# from bv.traj.run_gene_trends
trends = m.trends
```

</details>

Three words come back in these plots:

- **Pseudotime** is how far a cell has come, from 0 at the start cell to 1 at the furthest
  one. It is an order, not hours or days.
- A **branch** is a path to one kind of finished cell. It has the name of the cell type at
  its end.
- **Fate** is where a cell will probably end: one probability for each branch, together 1.

## Branches { #trajectory_plot }

Where do the cells start, and where do they go?

```python
bp.pl.trajectory_plot(m.sc, fate=fate)
```

![UMAP of bone marrow coloured by pseudotime with three arrows](../img/basic_trajectory.png){ width="620" height="451" }

### How to read it

- Each dot is a cell. Its colour is the pseudotime: dark cells are young, yellow ones have
  come far.
- With `colour_by="entropy"` the colour is how undecided a cell is. The number at the top of
  the colour bar is the value where all branches are equally likely.
- The ring is the start cell. You choose it: it is the second argument of
  `bv.traj.run_palantir`, and everything else depends on it.
- Each arrow is a branch and ends at its last cell. Where branches still run together, the
  arrow is dark.

The arrows are drawn to guide the eye. They are not a result. The order of the cells is in
the colours.

### Go further

#### Mark some cells

`cells` gives names to cells, so that you can find them again in the [bars
below](#fate_bars). `labels=True` writes the branches on the map.

```python
cells = {
    "Start": fate.start_cell,
    "A": "Run4_204959708298604",
    "B": "Run5_226953429968741",
    "C": "Run5_227357125462838",
}
bp.pl.trajectory_plot(
    m.sc, fate=fate, cells=cells, labels=True
)
```

![The same map with four marked cells and named branches](../img/trajectory.png){ width="620" height="451" }

#### Which cells have not decided?

Entropy is high while a cell can still go several ways, and zero when only one is left.

```python
bp.pl.trajectory_plot(
    m.sc, fate=fate, colour_by="entropy"
)
```

![The same map coloured by entropy](../img/trajectory_entropy.png){ width="620" height="451" }

??? info "All arguments of `trajectory_plot`"

    ::: bixverse_plots.pl.trajectory_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Fate on the map { #fate_map }

How likely is it for each cell to end in each branch? The [gene
map](embeddings.md#feature_plot) draws any number from zero up. Give it a table with the
place of every cell and a column per branch.

```python
umap = bv.pl.extract_embedding_data(
    m.sc, embedding="umap"
)
bp.pl.feature_plot(
    x=umap.join(
        fate.branch_probs, on="cell_id"
    ),
    features=fate.branches,
    value="probability",
    scale_mode="shared",
)
```

![Three maps, one per branch, coloured by probability](../img/basic_fate_embedding.png){ width="700" height="214" }

- There is one map per branch. Every map has the same cells.
- The colour is the probability to end in that branch. All maps share one scale, so you can
  compare them. Cells above its end are yellow too, and grey ones cannot end there.
- At the top, where the cells start, every branch is still possible.

### Fates of a few cells { #fate_bars }

Stacked bars are three lines of matplotlib. These are the cells marked in the map above.

```python
names = pl.DataFrame(
    {
        "name": list(cells),
        "cell_id": cells.values(),
    }
)
some = names.join(
    fate.branch_probs,
    on="cell_id",
    maintain_order="left",
)
colours = bp.lineage_colours(
    lineages={b: [b] for b in fate.branches}
)


def bars(ax):
    left = 0
    for branch in fate.branches:
        ax.barh(
            some["name"],
            some[branch],
            left=left,
            height=0.6,
            color=colours[branch],
            label=branch,
        )
        left = left + some[branch]
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fate probability")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncols=3,
    )


bp.panel(bars, letters=None).size(
    width=3.1, height=1.6
)
```

![Fate probabilities of four cells as stacked bars](../img/basic_fate.png){ width="440" height="227" }

The start cell still has all three. Cell C has almost lost the blue one, Erythroid. A bar of
one colour would be a cell that has decided.

### Cells of a branch { #branch_cells }

Which cells count as part of each branch? Look at this before you trust a gene trend, since
the trend is fitted on these cells.

```python
table = fate.pseudotime.join(
    fate.branch_probs, on="cell_id"
)


def chosen(branch):
    def draw(ax):
        ids = trends.branch_cells[branch]
        on = table["cell_id"].is_in(list(ids))
        for part, colour in (
            (table.filter(~on), "#c9cfd2"),
            (table.filter(on), colours[branch]),
        ):
            ax.scatter(
                part["pseudotime"],
                part[branch],
                s=2,
                color=colour,
                linewidths=0,
                rasterized=True,
            )
        ax.set_title(branch)
        ax.set_xlabel("Pseudotime")
        ax.set_ylabel("Fate probability")

    return draw


bp.panel(
    *map(chosen, fate.branches),
    share="y",
    letters=None,
).size(width="page", height=2)
```

![Cells chosen for each of three branches along pseudotime](../img/basic_branch_selection.png){ width="700" height="194" }

- There is one box per branch. Each dot is a cell: pseudotime to the right, the probability
  of that branch upwards.
- Coloured cells were chosen for the branch, grey ones were not.
- Early cells are chosen for all branches, because they have not decided. Later on, only
  cells with a high probability are left.

## Gene trends { #gene_trend_plot }

When does a gene go up or down, and in which branch?

```python
bp.pl.gene_trend_plot(trends, genes="GATA1")
```

![GATA1 along pseudotime, one line per branch](../img/basic_gene_trend.png){ width="340" height="264" }

### How to read it

- To the right cells are further along, upwards the gene is higher.
- Each line is a branch, and the dot is where that branch ends.
- The lines are fitted through the cells of the branch, so they are smooth. No band of
  uncertainty is drawn, because bixverse does not compute one.

*GATA1* is a gene of red blood cells. It goes up in the Erythroid branch only, the one that
ends in red blood cells.

### Go further

#### Several genes

Each gene has its own y axis, so compare the lines within a box.

```python
bp.pl.gene_trend_plot(
    trends,
    genes=["CD34", "GATA1", "MPO", "IRF8"],
)
```

![Trends of four genes along three branches](../img/gene_trend.png){ width="700" height="160" }

#### See the cells behind the lines

Add the object as `x` and the Palantir result as `fate`. Each row is now a gene and each
column a branch.

```python
bp.pl.gene_trend_plot(
    trends,
    genes=["CD34", "GATA1", "MPO"],
    x=m.sc,
    fate=fate,
)
```

![Cells and fitted lines of three genes along three branches](../img/gene_trend_cells.png){ width="670" height="565" }

The dots at zero are cells without a count of the gene. There are many, and they pull the
line down. That is why it runs below the other dots.

??? info "All arguments of `gene_trend_plot`"

    ::: bixverse_plots.pl.gene_trend_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false

## Heatmap of trends { #gene_trend_heatmap_plot }

Which genes mark the start and each end? It needs the `heatmap` extra, see
[Install](../learn/first_plot.md#install).

```python
bp.pl.gene_trend_heatmap_plot(trends)
```

![Forty genes along three branches, in blocks](../img/basic_gene_trend_heatmap.png){ width="650" height="640" }

### How to read it

- Each row is a gene and each column of blocks a branch. Pseudotime goes from left to right
  inside a branch.
- The colour is a z-score: red where the gene is above its own mean over all branches, blue
  below. The scale stops at 3 standard deviations.
- The genes are in blocks by the place where they are highest: at the start, or at the end
  of one branch. Each block has the ten that stand out most.
- A short branch ends early, because one step to the right is the same pseudotime in all of
  them.

### Go further

#### How high is the gene?

A z-score hides whether a gene is strong or weak. `show_level=True` writes its highest fitted
value beside the name.

```python
bp.pl.gene_trend_heatmap_plot(
    trends, show_level=True
)
```

![The same genes with their highest fitted expression](../img/gene_trend_heatmap_level.png){ width="680" height="643" }

??? info "All arguments of `gene_trend_heatmap_plot`"

    ::: bixverse_plots.pl.gene_trend_heatmap_plot
        options:
          show_root_heading: false
          show_root_toc_entry: false
