# p-values on a plot

Four plots can write p-values over their groups: `violin_plot`, `box_plot`,
`violin_box_plot` and `raincloud_plot`. This page is about which test to ask for and what
the answer means. The arguments and their defaults are those of ggpubr in R, and the names
of the tests those of scanpy.

## The data

Blood cells of eight donors. Half of the cells of each donor are untreated (`ctrl`), the
other half got interferon beta (`stim`).

```python
import bixverse as bv
import bixverse_plots as bp
import polars as pl

# 218 MB, the first time only
file = bv.io.download_kang_pbmc()
sc = bv.io.load_h5ad(directory="kang", h5_path=file, verbose=0)

# one row per cell
names = {
    "cell": "cell_type",
    "stim": "condition",
    "ind": "donor",
}
cells = bv.pl.extract_gene_expression(
    sc,
    features=["LGALS3", "GNLY", "ISG15"],
    obs_cols=[*names, "multiplets"],
)
cells = cells.filter(
    pl.col("multiplets") == "singlet"
).rename(names)

monocytes = cells.filter(
    pl.col("cell_type") == "CD14+ Monocytes"
)
nk = cells.filter(
    pl.col("cell_type") == "NK cells"
)
```

## Do not test cells

Does interferon change *LGALS3* in monocytes?

```python
bp.pl.violin_plot(
    monocytes,
    groupby="condition",
    variable="LGALS3",
    method="t-test",
)
```

![LGALS3 in control and stimulated monocytes, with p = 5.9 times ten to the minus 7](../img/stats_cells.png){ width="270" height="317" }

The p-value is 0.0000006, and yet the two violins look the same. The line under the plot
says what went wrong: "every value counted as independent". The test was told that 5,361
separate experiments were done. In truth there were eight donors. Cells of one donor share
their genes, their health that day and their tube, so they resemble each other. More cells
from the same people do not tell you what happens in other people.

This mistake is called pseudoreplication. With thousands of cells, almost any difference
becomes "significant".

## Test donors

Name the column with the donor in `sample_key`. The cells of each donor are averaged, and the test
compares those averages. The violins still show the cells.

```python
bp.pl.violin_plot(
    monocytes,
    groupby="condition",
    variable="LGALS3",
    method="t-test",
    sample_key="donor",
    paired=True,
)
```

![The same violins, tested on eight donors, with p = 0.10](../img/stats_donors.png){ width="270" height="303" }

Now p = 0.10. The data does not show that interferon changes this gene.

To see the eight donors themselves, average first and draw a box plot:

```python
means = monocytes.group_by(
    "donor", "condition"
).agg(pl.col("LGALS3").mean())
bp.pl.box_plot(
    x=means.sort("donor"),
    groupby="condition",
    variable="LGALS3",
    method="t-test",
    sample_key="donor",
    paired=True,
)
```

![Mean LGALS3 of eight donors, control and stimulated, joined by lines](../img/stats_box.png){ width="270" height="303" }

Every dot is a donor and every line joins the two halves of one donor. Six lines go down and
two go up, which is what "not sure" looks like.

## What pairing does

`paired=True` tells the test that each donor is in both groups. It then looks at the change
inside each donor. Here is *GNLY* in NK cells, first without pairing:

```python
means = (
    nk.group_by("donor", "condition")
    .agg(pl.col("GNLY").mean())
    .sort("donor")
)
apart = bp.pl.box_plot(
    means,
    groupby="condition",
    variable="GNLY",
    method="t-test",
    sample_key="donor",
)
joined = bp.pl.box_plot(
    means,
    groupby="condition",
    variable="GNLY",
    method="t-test",
    sample_key="donor",
    paired=True,
)
apart.title(title="Not paired") | joined.title(
    title="Paired"
)
```

![GNLY of eight donors, not paired with p = 0.32 and paired with p = 0.00032](../img/stats_paired.png){ width="550" height="350" }

The dots are the same in both. Donors differ a lot from each other, from 3.6 to 5.0 in the
control cells, and that hides the change on the left: p = 0.32. On the right you see that
all eight lines go up, each by a little: p = 0.00032.

Pair whenever the same donor gave both samples, before you look at the result. If the groups
are different people, such as patients and healthy controls, there is nothing to pair: keep
`sample_key` and leave `paired` out.

## Which test?

| Groups | Different donors in each | The same donors in each |
| --- | --- | --- |
| 2 | `"t-test"` or `"wilcoxon"` | the same, with `paired=True` |
| 3 or more | `"anova"` or `"kruskal"` | `"friedman"`, with `paired=True` |

Write the name as `method=` and add `sample_key="donor"` to all of them. In R these are `t.test`,
`wilcox.test`, `aov`, `kruskal.test` and `friedman.test`.

The t-test and ANOVA compare means. They expect the values to be roughly bell-shaped, which
is hard to check with a handful of donors. The other tests use only the order of the values,
so one extreme donor cannot decide the result. The price is that they need more donors to
reach a small p-value. Choose one before you see the p-values, and use the same one through
the whole paper.

The tests for three groups or more give one p-value for "is any group different?". Name the
pairs you care about in `comparisons=`.

## Eight donors have a limit

```python
bp.pl.box_plot(
    means,
    groupby="condition",
    variable="GNLY",
    method="wilcoxon",
    sample_key="donor",
    paired=True,
)
```

![The same donors with a Wilcoxon signed-rank test, p = 0.0078](../img/stats_floor.png){ width="270" height="317" }

All eight donors go up, and the p-value is 0.0078. This test cannot give less with eight
pairs. If interferon did nothing, each donor would go up or down like a coin. Eight heads in
a row have a chance of 1 in 2⁸ = 1 in 256. The test counts eight tails too, so 2 in 256,
which is 0.0078.

The same sum for fewer donors:

| Pairs | Smallest possible p |
| --- | --- |
| 5 | 0.063 |
| 6 | 0.031 |
| 7 | 0.016 |
| 8 | 0.0078 |
| 10 | 0.0020 |

With five donors or fewer, a paired Wilcoxon test never goes below 0.05.

If two donors change by the same amount, they are a tie, and the p-value is an approximation.
R can miss a tie between decimal numbers, such as 0.3 - 0.1 and 0.4 - 0.2, so its p-value
may differ then.

## Many tests at once

Test 20 genes that do nothing, and one of them will on average have p < 0.05 by luck. So
p-values are made larger when there are several on a plot. The default is Holm's method, as
in R's `p.adjust`:

1. Sort the p-values from small to large.
2. With five tests, multiply the smallest by 5, the next by 4, and so on.
3. A p-value never becomes smaller than the one before it, or larger than 1.

```python
five = [
    "CD4 T cells",
    "CD8 T cells",
    "NK cells",
    "B cells",
    "CD14+ Monocytes",
]
means = (
    cells.filter(
        pl.col("cell_type").is_in(five)
    )
    .group_by("cell_type", "condition", "donor")
    .agg(pl.col("ISG15").mean())
    .sort("cell_type", "condition", "donor")
)
bp.pl.box_plot(
    means,
    groupby="cell_type",
    variable="ISG15",
    split_by="condition",
    method="wilcoxon",
    sample_key="donor",
    paired=True,
)
```

![ISG15 of eight donors in five cell types, every p-value 0.039](../img/stats_holm.png){ width="550" height="327" }

*ISG15* goes up in all eight donors in every cell type. Each p-value alone is 0.0078, and
five of them give 5 × 0.0078 = 0.039 for the first. The others cannot be smaller, so all
five read 0.039.

`p_adjust_method="BH"` is the milder choice for long lists: it limits the share of false
hits among your hits. `"none"` leaves the p-values as they are, and the line under the plot
then says so.

## Read the line under the plot

It says how the p-values were made, so copy it into your legend. For the plot above:

> Wilcoxon signed-rank, paired by donor (n = 8), Holm adjusted

- **Wilcoxon signed-rank** is the test. It is always two-sided: up and down both count.
- **paired by donor (n = 8)** says what one observation is, and how many there were.
- **Holm adjusted** says that the p-values were corrected for the number of tests.

If it reads "every cell counted as independent", you are testing cells: add `sample_key`. For a
table it says "every value", which is right only if the table has one row per donor.

## What a p-value does not say

- It does not say how large the change is. Read that from the plot.
- A p-value over 0.05 does not mean "no change". Eight donors miss small changes.
- These tests are for a few genes that you chose in advance. To search all genes, use
  differential expression on donors, such as `bv.de.pseudobulk_dge`, and draw it with
  [`volcano_plot`](../plots/differential.md#volcano_plot). A gene that you picked from such
  a list has already been tested, so do not test it again on a violin.
- Values at 0 cannot be drawn on a log axis. They are then left out of the test too, and the
  line under the plot says so.

All arguments are on the page of the [distribution
plots](../plots/distributions.md#violin_plot).
