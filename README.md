# bixverse-plots

Single cell plots for papers, in Python, built on matplotlib and
[bixverse](https://github.com/bixverse/bixverse).

**[Gallery and docs](https://bixverse.github.io/bixverse-plots/)**: start with
[Your first plot](https://bixverse.github.io/bixverse-plots/learn/first_plot/).

```bash
pip install "bixverse[embed]" "bixverse-plots[heatmap] @ git+https://github.com/bixverse/bixverse-plots"
```

`embed` adds the UMAP to bixverse. `heatmap` adds Marsilea, which draws the heatmaps. Leave it
out if you need none.

```python
import bixverse_plots as bp

# sc is a bixverse object, results a table of a differential expression test
umap = bp.pl.embedding_plot(sc, embedding="umap", colour_by="cell_type")
volcano = bp.pl.volcano_plot(results)
(umap | volcano).save(path="figure_1.pdf")
```

- `bp.pl` has 32 plots, one function each. The 10 that `bixverse.pl` has too keep their names
  and first arguments.
- `a | b`, `a / b` and `bp.panel(...)` put plots together, as patchwork does in R.
- `.ax` gives the matplotlib axes, for anything else.

## Development

A new plot gets its own function only if it draws marks that no other plot can, or takes a
result that a general plot would silently get wrong. Otherwise write a recipe in the docs with
a row in [Which plot do I need?](docs/learn/which_plot.md).

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run --all-extras --group docs python dev/figures.py  # the pictures of the docs
uv run --all-extras --group docs python dev/thumbs.py   # the drawings of the gallery
uv run --group docs zensical serve                      # the docs, on localhost:8000
```
