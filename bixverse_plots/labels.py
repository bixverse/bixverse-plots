"""Cluster labels, a cell-count legend and corner axes for embeddings."""

import itertools
import math
import warnings
from typing import Literal, cast
from unittest.mock import patch

import bixverse as bv
import numpy as np
import polars as pl
import textalloc
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.transforms import Bbox

_ARROW_PT = 11 / 25.4 * 72  # both corner arrows are 11 mm


@beartype
def annotate_embedding(
    ax: Axes,
    frame: pl.DataFrame,
    label_by: str,
    *,
    labels: bool = False,
    colours: dict[str, str] | None = None,
    name: str = "UMAP",
) -> Axes:
    """Give an embedding a cell-count legend, corner axes and cluster labels.

    `embedding_plot` calls it on the axes it has drawn. Any legend there is
    replaced, and the axis frame is swapped for two short arrows.

    Args:
        ax: Axes holding the scatter.
        frame: One row per cell, with `label_by`, `dim_1` and `dim_2`.
        label_by: Cluster column. Rows where it is null get no label.
        labels: Also draw one boxed label per cluster, off the points and joined
            to the cluster median. Where the names would cover more than a fifth
            of the map, the boxes hold numbers and the legend says which is which.
        colours: Colour per cluster name. Defaults to the colours
            `bixverse.pl.embedding_plot` uses. It does not recolour the points,
            so pass the colours they were drawn with.
        name: Prefix of the arrow labels, as in `UMAP1` and `UMAP2`.

    Returns:
        The axes.

    Raises:
        ValueError: If a column or a cluster colour is missing.

    Examples:
        >>> ax = bv.pl.embedding_plot(frame, embedding="umap", colour_by="cell_type")
        >>> annotate_embedding(ax, frame, label_by="cell_type", labels=True)
    """
    if missing := [c for c in (label_by, "dim_1", "dim_2") if c not in frame.columns]:
        raise ValueError(f"Columns not in frame: {missing}")
    cells = frame.drop_nulls(label_by)
    # an Enum sorts in its own order and numbers numerically, as in bixverse
    levels = cells[label_by].unique().sort().cast(pl.String).to_list()
    cells = cells.with_columns(pl.col(label_by).cast(pl.String))
    if colours is None:
        palette = bv.pl.bx_colors("main", n=max(len(levels), 1))
        colours = dict(zip(levels, palette, strict=False))
    if unknown := [v for v in levels if v not in colours]:
        raise ValueError(f"No entry in `colours` for: {unknown}")

    fontsize = 6
    _count_legend(ax, cells[label_by], levels, colours, fontsize, False)
    _corner_axes(ax, name, fontsize)
    numbered = False
    if labels and levels:
        figure = ax.get_figure(root=True)
        assert figure is not None
        figure.canvas.draw()  # the legend takes its room from the map
        if numbered := _crowded(ax, levels, fontsize):
            _count_legend(ax, cells[label_by], levels, colours, fontsize, True)
    keys = [str(i + 1) for i in range(len(levels))] if numbered else levels

    if labels and levels:
        rows = cells.group_by(label_by).agg(
            pl.col("dim_1").median(), pl.col("dim_2").median()
        )
        centres = {level: (cx, cy) for level, cx, cy in rows.iter_rows()}
        xs, ys = np.array([centres[v] for v in levels], dtype=float).T
        _boxed_labels(
            ax,
            xs,
            ys,
            keys,
            [colours[v] for v in levels],
            fontsize,
            avoid_x=frame["dim_1"].to_numpy(),
            avoid_y=frame["dim_2"].to_numpy(),
        )
    return ax


@beartype
def _crowded(ax: Axes, names: list[str], fontsize: float | int) -> bool:
    """Whether boxed names would hide the map, so that numbers go in the boxes."""
    figure = ax.get_figure(root=True)
    assert figure is not None
    box = ax.get_window_extent()
    room = box.width * box.height * (72 / figure.dpi) ** 2
    taken = sum((0.57 * len(n) + 0.5) * 1.6 * fontsize**2 for n in names)
    return bool(taken > 0.2 * room)


@beartype
def _count_legend(
    ax: Axes,
    column: pl.Series,
    levels: list[str],
    colours: dict[str, str],
    fontsize: float | int,
    numbered: bool,
) -> None:
    """A frameless legend to the right, with the number of cells per cluster."""
    for old in [a for a in ax.get_children() if isinstance(a, Legend)]:
        old.remove()
    counts = dict(column.value_counts().iter_rows())
    figure = ax.get_figure()
    assert figure is not None
    # a figure space is as wide as a digit, so the names start in line
    digits = len(str(len(levels)))
    numbers = [
        f"{i:\u2007>{digits}}  " if numbered else "" for i in range(1, len(levels) + 1)
    ]
    rows = max(1, int(figure.bbox.height / figure.dpi * 72 / (1.45 * fontsize)))
    ax.legend(
        handles=[
            Patch(
                color=colours[v],
                label=f"{number}{v} ({counts[v]:,})",
            )
            for v, number in zip(levels, numbers, strict=True)
        ],
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        ncols=max(1, math.ceil(len(levels) / rows)),
        frameon=False,
        fontsize=fontsize,
        handlelength=0.9,
        handleheight=0.9,
        handletextpad=0.5,
        labelspacing=0.35,
    )


@beartype
def _corner_axes(ax: Axes, name: str, fontsize: float | int) -> None:
    """Swap the frame for two short arrows in the bottom left corner."""
    ax.set_axis_off()
    arrow = {
        "arrowstyle": "<-,head_width=0.18,head_length=0.35",
        "color": "black",
        "lw": 0.7,
        "shrinkA": 0,
        "shrinkB": 0,
    }
    for tip in ((_ARROW_PT, 0), (0, _ARROW_PT)):
        ax.annotate(
            "",
            (0, 0),
            tip,
            "axes fraction",
            "offset points",
            arrowprops=arrow,
            fontsize=fontsize,
        )
    ax.annotate(
        f"{name}1",
        (0, 0),
        (_ARROW_PT / 2, -2),
        "axes fraction",
        "offset points",
        ha="center",
        va="top",
        fontsize=fontsize,
    )
    ax.annotate(
        f"{name}2",
        (0, 0),
        (-2, _ARROW_PT / 2),
        "axes fraction",
        "offset points",
        ha="right",
        va="center",
        rotation=90,
        fontsize=fontsize,
    )


@beartype
def _extent(text: Text) -> Bbox:
    """The drawn extent of a label's box, in pixels."""
    patch = text.get_bbox_patch()
    assert patch is not None
    return patch.get_window_extent()


@beartype
def _boxed_labels(
    ax: Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    texts: list[str],
    colours: list[str],
    fontsize: float | int,
    *,
    avoid_x: np.ndarray,
    avoid_y: np.ndarray,
    tidy_lines: bool = True,
    min_distance: float = 0.04,
    fontstyle: Literal["normal", "italic"] = "normal",
) -> list[Text]:
    """Boxed labels off the points, each joined to (xs, ys) in its own colour.

    Args:
        ax: Axes to draw on, with its limits set.
        xs: Anchor x of each label, in data units.
        ys: Anchor y of each label, in data units.
        texts: One label per anchor.
        colours: One box and connector colour per anchor.
        fontsize: Text size in points.
        avoid_x: x of the points the boxes must not cover.
        avoid_y: y of the points the boxes must not cover.
        tidy_lines: Keep connectors from crossing and from running under boxes.
            With many labels this can leave no free spot, and a box then lands
            on points.
        min_distance: Closest a box may sit to its anchor, as a share of the axes.
        fontstyle: Matplotlib font style of the names.

    Returns:
        The text objects, in the order of `texts`.
    """
    root = ax.get_figure(root=True)
    assert isinstance(root, Figure)
    root.canvas.draw()  # textalloc needs the final axes size and limits
    cloud = np.column_stack([avoid_x, avoid_y])
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    # one point per 2 pt cell: textalloc's memory grows with the number of points
    cells = ax.transData.transform(cloud) // (2 * root.dpi / 72)
    thinned = cloud[np.unique(cells, axis=0, return_index=True)[1]]

    def place(distance: float) -> tuple[list[Text], list[Line2D | None], int]:
        # shortcut: textalloc 1.2.4 crashes on a SubFigure axes, so it is handed the
        # root figure; drop this once fixed upstream.
        ax.get_figure = lambda *_, **__: root
        try:
            # drawn above; a layout now would take the axes for the root figure's own
            with patch.object(root, "draw_without_rendering", lambda: None):
                _, _, text_objects, line_objects = textalloc.allocate(
                    ax,
                    xs,
                    ys,
                    texts,
                    x_scatter=thinned[:, 0],
                    y_scatter=thinned[:, 1],
                    textsize=fontsize,
                    linecolor=colours,
                    linewidth=0.6,
                    margin=0.018,  # room around each box, share of the axes
                    min_distance=distance,
                    max_distance=0.6,
                    nbr_candidates=2000,
                    avoid_label_lines_overlap=tidy_lines,
                    avoid_crossing_label_lines=tidy_lines,
                )
        finally:
            del ax.get_figure
        # draw_all is on, so every label has a text; a line is None if it has no length
        placed = cast(list[Text], text_objects)
        lines = cast(list[Line2D | None], line_objects)

        for text, colour in zip(placed, colours, strict=True):
            text.set_fontstyle(fontstyle)
            text.set_bbox(
                {"boxstyle": "round,pad=0.25", "fc": "white", "ec": colour, "lw": 0.9}
            )
        root.canvas.draw()

        # textalloc ignores the box padding, so a box can stick out of the axes
        area = ax.get_window_extent()
        for text, line in zip(placed, lines, strict=True):
            box = _extent(text)
            dx = max(area.x0 - box.x0, 0) + min(area.x1 - box.x1, 0)
            dy = max(area.y0 - box.y0, 0) + min(area.y1 - box.y1, 0)
            if dx or dy:
                old = np.array(text.get_position())
                here = ax.transData.transform(old)
                new = ax.transData.inverted().transform((here[0] + dx, here[1] + dy))
                text.set_position((new[0], new[1]))
                if line is not None:
                    line_x, line_y = (np.array(d, dtype=float) for d in line.get_data())
                    line_x[0] += new[0] - old[0]
                    line_y[0] += new[1] - old[1]
                    line.set_data(line_x, line_y)
        root.canvas.draw()

        points = ax.transData.transform(cloud)  # the layout may have moved the axes
        anchors = ax.transData.transform(np.column_stack([xs, ys]))
        left = _untangle(ax, anchors, points, placed, lines)
        root.canvas.draw()
        return placed, lines, left

    # another starting layout gets most crossings that untangling cannot
    best: tuple[list[Text], list[Line2D | None], int] | None = None
    for factor in (1.0, 1.6, 2.5):
        attempt = place(min_distance * factor)
        worse = attempt
        if best is None or attempt[2] // 100 < best[2] // 100:
            worse, best = best, attempt
        for artist in [*worse[0], *worse[1]] if worse else []:
            if artist is not None:
                artist.remove()
        if attempt[2] < 100:  # no lines cross
            break
    assert best is not None
    placed = best[0]
    tangled = sum(divmod(best[2], 100))  # crossings, and lines under a box

    points = ax.transData.transform(cloud)
    boxes = [_extent(t) for t in placed]
    covered = sum(bool(b.count_contains(points)) for b in boxes)
    clashes = sum(a.overlaps(b) for a, b in itertools.combinations(boxes, 2))
    faults = [
        f"{number} {what}"
        for number, what in (
            (covered, "label(s) cover points"),
            (clashes, "pair(s) of labels overlap"),
            (tangled, "line(s) cross another or run under a label"),
        )
        if number
    ]
    if faults:
        warnings.warn(
            f"{', '.join(faults)}; use a larger figure or fewer labels",
            UserWarning,
            stacklevel=2,
        )
    return placed


@beartype
def _untangle(
    ax: Axes,
    anchors: np.ndarray,
    points: np.ndarray,
    placed: list[Text],
    lines: list[Line2D | None],
) -> int:
    """Move boxes until no connector crosses another or runs under a box.

    textalloc can rule this out itself, but then twenty names do not all find a
    free spot. So afterwards, one box at a time (or two, swapping places) is
    moved wherever that leaves fewest faults, covering no point and no box.
    While lines cross, a move may leave as many faults as before if the layout
    is a new one, which gets past dead ends. Everything is in display units. No
    box moves when there is no fault. Returns a score of the faults left, 0 for
    none.
    """
    root = ax.get_figure(root=True)
    assert isinstance(root, Figure)
    pt = root.dpi / 72
    points = points[points[:, 0].argsort()]  # so that a box looks at few of them
    across = points[:, 0]
    area = ax.get_window_extent()
    extents = [_extent(t) for t in placed]
    half = np.array([(e.width / 2, e.height / 2) for e in extents])
    start = np.array([((e.x0 + e.x1) / 2, (e.y0 + e.y1) / 2) for e in extents])
    centres = start.copy()
    linked = np.array([line is not None for line in lines])

    def faults(c: np.ndarray) -> tuple[int, float, np.ndarray]:
        """The faults, the total connector length, and who is involved."""
        ends = np.clip(anchors, c - half, c + half)
        d = ends - anchors

        def turn(p: np.ndarray) -> np.ndarray:  # side of p from each connector
            return np.sign(
                d[:, None, 0] * (p[None, :, 1] - anchors[:, None, 1])
                - d[:, None, 1] * (p[None, :, 0] - anchors[:, None, 0])
            )

        apart = turn(anchors) * turn(ends) < 0
        pair = np.outer(linked, linked)
        crossed = np.triu(apart & apart.T & pair, 1)
        # where on each connector, 0 to 1, it enters and leaves each box
        step = np.where(d == 0, 1e-9, d)[:, None]
        lo, hi = ((c + side * half - anchors[:, None]) / step for side in (-1, 1))
        enter = np.minimum(lo, hi).max(axis=2)
        leave = np.maximum(lo, hi).min(axis=2)
        under = (enter < leave) & (enter < 1) & (leave > 0) & linked[:, None]
        np.fill_diagonal(under, False)
        involved = crossed.any(0) | crossed.any(1) | under.any(0) | under.any(1)
        length = float(np.hypot(*d[linked].T).sum())
        # a crossing is worse than any number of lines under a box
        score = int(100 * crossed.sum() + under.sum())
        return score, length, np.flatnonzero(involved)

    def free(c: np.ndarray, moved: tuple[int, ...]) -> bool:
        """Whether the moved boxes are inside the axes and on nothing."""
        for i in moved:
            low, high = c[i] - half[i], c[i] + half[i]
            if (low < (area.x0, area.y0)).any() or (high > (area.x1, area.y1)).any():
                return False
            gap = np.abs(c - c[i]) - (half + half[i]) - 3 * pt
            hit = (gap < 0).all(axis=1)
            hit[i] = False
            if hit.any():
                return False
            first = np.searchsorted(across, low[0] - pt, "right")
            last = np.searchsorted(across, high[0] + pt, "left")
            up = points[first:last, 1]
            if ((up > low[1] - pt) & (up < high[1] + pt)).any():
                return False
        return True

    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ways = np.column_stack([np.cos(angles), np.sin(angles)])
    count, now, involved = faults(centres)
    seen = {centres.round().tobytes()}
    # shortcut: with more than 25 labels in a fault, moving them takes minutes and
    # does not make them readable; drop the cap if placing gets quicker
    for _ in range(30):
        if not count or len(involved) > 25:
            break
        best = (count, np.inf, centres)
        for i in involved:
            trials = []
            for way in ways:
                # distance from the anchor at which the box edge leaves it
                edge = (half[i] / np.maximum(np.abs(way), 1e-9)).min()
                for reach in (4, 10, 18, 28):
                    trial = centres.copy()
                    trial[i] = anchors[i] + way * (edge + reach * pt)
                    trials.append((trial, (i,)))
            for j in range(len(placed)):
                if j != i:
                    trial = centres.copy()
                    trial[[i, j]] = centres[[j, i]]
                    trials.append((trial, (i, j)))
            for trial, moved in trials:
                if not free(trial, moved):
                    continue
                n, length, _ = faults(trial)
                if len(moved) == 2 and length > now:
                    continue  # a longer line is no better than the fault
                if (n, length) < best[:2] and trial.round().tobytes() not in seen:
                    best = (n, length, trial)
        # a crossing is worth a sideways move, a line under a box is not
        if best[1] == np.inf or (best[0] >= count and count < 100):
            break
        centres = best[2]
        seen.add(centres.round().tobytes())
        count, now, involved = faults(centres)

    back = ax.transData.inverted()
    ends = np.clip(anchors, centres - half, centres + half)
    for i in np.flatnonzero((centres != start).any(axis=1)):
        here = ax.transData.transform(placed[i].get_position())
        placed[i].set_position(tuple(back.transform(here + centres[i] - start[i])))
    # every connector is drawn as it was judged: to the nearest point of its box
    for i, line in enumerate(lines):
        if line is not None:
            line.set_data(*back.transform([ends[i], anchors[i]]).T)
    return count
