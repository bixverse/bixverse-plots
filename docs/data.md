# Data

The pages under Learn load their data themselves. The pages under Plots and the page on
panels take it from a file, `data.py`, so that each example stays short.

## Use it yourself

1. Copy the file [below](#the-file) and save it as `data.py` in the folder of your notebook.
2. Install what it needs, as in [Your first plot](learn/first_plot.md#install).
3. Run the block "The data on this page" at the top of a plot page.

The first call downloads the public data and computes the maps, clusters and tests. The
result is kept, so the next call takes a second or two. It is written to a folder `.data`,
which lies beside the folder that holds `data.py`. Delete it to start again.

| Function | Data | Time |
| --- | --- | --- |
| `kang()` | 24,673 blood cells of eight donors, untreated and treated with interferon beta ([Kang et al. 2018](https://doi.org/10.1038/nbt.4042)), 218 MB | 20 s |
| `marrow()` | 4,142 young cells of the bone marrow ([Setty et al. 2019](https://doi.org/10.1038/s41587-019-0068-4)) | 6 s |
| `pbmc_mito()` | 10,049 blood cells in three samples from 10x Genomics | 5 s |
| `kang_metacells()` | Metacells of `kang()` | 90 s |
| `kang_activity()` | Transcription factor scores of `kang()`, with the [CollecTRI](https://zenodo.org/records/8192729) network, 4 MB | 8 s |
| `kang_sweep()`, `kang_programmes()` | Gene programmes of `kang()` | 150 s |
| `multiome()`, `multiome_links()` | 3,000 blood cells from 10x Genomics, RNA and ATAC | 20 s |

The time is that of the first call, without the download, on a computer with 4 cores. The
data of 10x Genomics has the licence CC BY 4.0.

## The file

``` { .py title="data.py" }
--8<-- "dev/data.py"
```

## How the pictures are made

Every picture on this site was drawn by the code above it. In the repository,
`dev/figures.py` runs the blocks of all pages and saves what they show:

```bash
uv run --all-extras --group docs \
    python dev/figures.py
```
