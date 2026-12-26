"""The strongest rows of a table of scores. Nothing is tested here."""

import textwrap
from collections.abc import Sequence

import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from bixverse_plots.look import (
    DOWN,
    GREY,
    UP,
    _listed,
    _note,
    _open,
    _pick,
    _plottable,
    _titled,
    _width,
)
from bixverse_plots.panels import _new_axes, atomic

_PALE = {UP: "#dfa9ab", DOWN: "#a9c3cf"}
_SCORES = {"es": "Score", "nes": "NES"}


@atomic
@beartype
def bar_plot(
    frame: pl.DataFrame,
    terms: str | Sequence[str] | None = None,
    *,
    n_terms: int = 10,
    term: str = "source",
    score: str = "es",
    fdr: str | None = None,
    fdr_threshold: float | int = 0.05,
    x_label: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """The strongest rows of a table of numbers with a sign, as bars.

    Such as the scores of transcription factors, the NES of GSEA or fold changes. Red
    bars go right, blue ones left.

    Args:
        frame: One row per bar, so the scores of one comparison. Rows without a
            score are dropped.
        terms: Draw exactly these. Defaults to the `n_terms` strongest each way.
        n_terms: How many to show each way, up and down.
        term: Column with the names, such as transcription factors or genes.
        score: Column with the length of the bar.
        fdr: Column with the adjusted p value. Only terms under `fdr_threshold` are
            then drawn. Of `terms`, the others are drawn pale. Rows without one are
            dropped.
        fdr_threshold: Significant terms are below this.
        x_label: Title of the x axis. Defaults to the name of `score` in words.
        ax: Your own axes, to draw on at once. Make and save the figure inside
            `plt.style.context("bixverse_plots.nature")`.

    Returns:
        The plot.

    Raises:
        ValueError: If a column or term is missing, there is nothing to draw, a term
            has two rows, a score is infinite, `terms` is empty, or `n_terms` is
            below 1.

    Examples:
        >>> bar_plot(frame=scores.filter(cell_type="B cell"))
    """
    if n_terms < 1:
        raise ValueError("`n_terms` must be at least 1")
    asked = None if terms is None else _listed(terms)
    if asked == []:
        raise ValueError("`terms` is empty")
    numbers = (score, fdr) if fdr else (score,)
    data = _plottable(frame, (term, *numbers), numbers).drop_nulls(term)
    if frame[score].is_infinite().any():
        raise ValueError(f"A `{score}` is infinite: cap it")
    if not data.height:
        raise ValueError("No scores to draw")
    if data[term].is_duplicated().any():
        raise ValueError(f"There is more than one row for the same `{term}`")
    values = data[score].to_numpy().astype(float)
    clear = np.ones(len(values), bool)
    if fdr:
        clear = data[fdr].to_numpy() < fdr_threshold
    drawn = clear & (values != 0)
    if asked is None and not drawn.any():
        below = f" with a `{fdr}` below {fdr_threshold}" if fdr else ""
        raise ValueError(f"Every term{below} has a score of zero, or there is none")
    rows = _pick(data[term], -np.abs(values), values, drawn, n_terms, asked, term)
    rows = rows[np.argsort(-values[rows], kind="stable")]
    names = [  # long names of pathways on several lines
        # joined by _, as in MSigDB, and too long for one line: then also break there
        textwrap.fill(
            name.replace("_", "_ ") if len(name) > 60 else name,
            38,
            break_long_words=False,
        ).replace("_ ", "_")
        for name in data[term].cast(pl.String).gather(rows.tolist())
    ]
    values, clear = values[rows], clear[rows]
    if ax is None:
        lines = [line for name in names for line in name.split("\n")]
        row = max(0.17, 0.12 * max(name.count("\n") + 1 for name in names))
        ax = _new_axes(2.1 + _width(lines), 0.6 + row * len(names))
    solid = np.where(values < 0, DOWN, UP).tolist()
    colours = [c if ok else _PALE[c] for c, ok in zip(solid, clear, strict=True)]
    ax.barh(np.arange(len(names)), values, height=0.72, color=colours)
    ax.axvline(0, color=GREY, linewidth=0.5)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.margins(x=0.05)
    _open(ax, left=False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel(x_label or _SCORES.get(score) or _titled(score))
    if not clear.all():
        _note(ax, f"Pale: FDR \u2265 {fdr_threshold:g}")
    return ax
