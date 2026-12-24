"""Non-negative matrix factorisation: which cells use the programmes.

The top genes of the programmes are `program_plot`, in `trends`.
"""

from collections.abc import Mapping, Sequence

import bixverse as bv
import numpy as np
import polars as pl
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from bixverse_plots.look import (
    Cells,
    Lineages,
    _arrange,
    _colours,
    _levels,
    _note,
    _open,
    _width,
)
from bixverse_plots.panels import _new_axes, atomic
from bixverse_plots.trends import _title

_GAP = 0.012  # of the width, between two cell types
_USED = 1e-6  # the solver writes 1e-10 for no usage


@atomic
@beartype
def nmf_usage_plot(
    x: Cells,
    usage: "bv.nmf.ConsensusNmfResult | pl.DataFrame",
    grouping_variable: str,
    *,
    max_cells_per_group: int | None = 200,
    seed: int = 42,
    lineages: Lineages | None = None,
    group_order: Sequence[str] | None = None,
    titles: Mapping[str, str] | None = None,
    colours: Mapping[str, str] | None = None,
) -> Axes:
    """What share of every cell each programme makes up, by cell type.

    Every column is one cell and its programmes fill it to 100 %. Inside a type
    the cells are ordered by the programme that is largest there. No more than
    `max_cells_per_group` cells of a type are drawn, taken at random, so that rare
    types stay visible. A very small type is drawn wider than its share, so that it
    can be seen.

    Args:
        x: The object, or its `obs` table, for the cell types.
        usage: `bixverse.nmf.consensus_nmf` result, whose programmes all have the
            same length, so that their scores compare. Or a table with `cell_idx`
            and one column per programme.
        grouping_variable: obs column with the cell type.
        max_cells_per_group: Cells drawn per group at most; `None` for all.
        seed: Seed of the draw.
        lineages: Lineage name to its cell types, which sets the order.
        group_order: The cell types from left to right.
        titles: Programme column to the name in the key.
        colours: Colour per programme column.

    Returns:
        The plot.

    Raises:
        ValueError: If a column is missing, no cell is in both tables, or
            `group_order`, `lineages` or `colours` miss a level, or
            `max_cells_per_group` is below 1.

    Examples:
        >>> res = bv.nmf.consensus_nmf(sc, k=8)
        >>> nmf_usage_plot(sc, res, "cell_type")
    """
    table = usage if isinstance(usage, pl.DataFrame) else bv.nmf.get_data(usage)
    obs = x if isinstance(x, pl.DataFrame) else x.obs(filtered=True)
    for frame, column in ((table, "cell_idx"), (obs, "cell_idx")):
        if column not in frame.columns:
            raise ValueError(f"No column `{column}`: {frame.columns}")
    if grouping_variable not in obs.columns:
        raise ValueError(f"Columns not in obs: {[grouping_variable]}")
    programmes = [c for c in table.columns if c != "cell_idx"]
    cells = table.join(
        obs.select("cell_idx", pl.col(grouping_variable).alias("_type")),
        on="cell_idx",
    ).drop_nulls()
    if not cells.height:
        raise ValueError("No cell is in both tables")
    if max_cells_per_group is not None and max_cells_per_group < 1:
        raise ValueError("max_cells_per_group must be at least 1")
    groups = _levels(cells["_type"])
    order = [t for block in _arrange(groups, lineages, None)[0] for t in block]
    if group_order is not None:
        if sorted(group_order) != sorted(groups):
            raise ValueError(f"`group_order` must hold each of: {groups}")
        order = list(group_order)
    share = cells.select(pl.col(programmes).cast(pl.Float64)).to_numpy()
    share = np.where(share > _USED, share, 0)
    total = share.sum(axis=1, keepdims=True)
    share = share / np.where(total > 0, total, 1)
    of = cells["_type"].cast(pl.String).to_numpy()
    shades = np.array([to_rgb(c) for c in _colours(programmes, colours)])

    rng = np.random.default_rng(seed)
    blocks, capped = [], False
    for group in order:
        rows = np.flatnonzero(of == group)
        if max_cells_per_group is not None and len(rows) > max_cells_per_group:
            rows, capped = rng.choice(rows, max_cells_per_group, replace=False), True
        lead = share[rows].mean(axis=0).argmax()
        blocks.append(share[rows[np.argsort(-share[rows, lead], kind="stable")]])
    sizes = np.array([len(b) for b in blocks])
    sizes = np.maximum(sizes, 0.04 * sizes.max())  # one cell has to be seen
    wide = sizes / sizes.sum() * (1 - _GAP * (len(blocks) - 1))
    long = max(map(len, order)) * 0.055 > 5.2 * 0.8 * (wide.min() + _GAP)
    names = [_title(p, titles) for p in programmes]
    columns = -(-len(names) // 15)
    # long names under the bars or in the key get their own room
    wider = max(columns * (_width(names) + 0.3) - 0.9, 0)
    taller = max(_width(order) - 0.7, 0) if long else 0
    if long:  # and the bars stay as tall as the key
        taller += max(0.12 * -(-len(names) // columns) - 0.75, 0)
    ax = _new_axes(5.2 + wider, 1.9 + taller)
    left = 0.0
    levels = (np.arange(400) + 0.5) / 400
    ticks = []
    for block, width in zip(blocks, wide, strict=True):
        # an image, so that no white line shows between two cells
        tops = np.cumsum(block, axis=1)
        which = np.stack([np.searchsorted(top, levels) for top in tops], axis=1)
        picture = np.vstack([shades, [1, 1, 1]])[which]
        ax.imshow(
            picture, extent=(left, left + width, 0, 100), origin="lower",
            aspect="auto", interpolation="nearest",
        )  # fmt: skip
        ticks.append(left + width / 2)
        left += width + _GAP
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("% of total score")
    ax.set_xticks(ticks, order, rotation=90 if long else 0)
    _open(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)

    ax.legend(
        handles=[
            Patch(color=c, label=name)
            for c, name in zip(shades.tolist(), names, strict=True)
        ][::-1],  # as they are stacked
        loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=0.8,
        handleheight=0.8, labelspacing=0.35, ncols=columns,
    )  # fmt: skip
    if capped:
        _note(ax, f"At most {max_cells_per_group:,} cells per group, drawn at random")
    return ax
