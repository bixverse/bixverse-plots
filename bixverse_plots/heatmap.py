"""What the heatmaps drawn with Marsilea share.

Needs the extra: `pip install "bixverse-plots[heatmap]"`.
"""

from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import QuadMesh
from matplotlib.colors import to_hex
from matplotlib.figure import Figure, SubFigure
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from matplotlib.offsetbox import DrawingArea
from matplotlib.text import Text
from matplotlib.ticker import Formatter

from bixverse_plots.panels import _new_figure


def _marsilea():
    # importing marsilea rewrites the legend rcParams; rc_context puts them back
    with rc_context():
        import marsilea as ma
        import marsilea.plotter as mp
    return ma, mp


def _render(board: Any, figure: Figure | SubFigure) -> Any:
    # shortcut: marsilea's legends start on `plt.gca()`, which knows no figure made
    # without pyplot; drop this once legendkit takes the axes it is given.
    with patch.object(plt, "gca", figure.gca):
        return board.render(figure)


def _finish(build: Callable[..., Any], pad: float = 0.1) -> Any:
    """Render the board on the figure we are given, and return it.

    All its keys go in one column at the right, `pad` inches from the board.

    `build(wider, taller)` makes the board with its tiles that many inches larger.
    Marsilea places everything as fractions of its own size, so a figure of
    another size has to be met by the tiles, or the names are squeezed.
    """

    above = below = 0.0  # inches past the board, for keys taller than it

    def keyed(wider: float = 0, taller: float = 0):
        board = build(wider, taller)
        board.set_margin((0.03 + above, 0.03, 0.03 + below, 0.03))
        board.add_legends(stack_size=99, align_legends="left", box_padding=0, pad=pad)
        return board

    # marsilea lays the figure out itself, which constrained layout breaks
    with rc_context({"figure.constrained_layout.use": False}):
        scratch = Figure()
        FigureCanvasAgg(scratch)
        board = _render(keyed(), scratch)  # its size is known once it is drawn
        natural = scratch.get_size_inches()
        keys = board.layout.get_legend_ax().get_tightbbox()
        below = max(0.0, 0.03 - keys.y0 / scratch.dpi)
        above = max(0.0, keys.y1 / scratch.dpi + 0.03 - natural[1])
        natural[1] += above + below
        figure = _new_figure(*natural)
        root = figure.get_figure(root=True)
        assert root is not None
        spare = np.round(np.asarray(figure.bbox.size) / root.dpi - natural, 3)
        # the figure has the size asked for, which marsilea would set back
        with patch.object(figure, "set_size_inches", lambda *_: None, create=True):
            board = _render(keyed(*spare), figure)
            # names that turn upright on a narrower board make it taller than asked
            over = board.layout.get_figure_size()[1] - figure.bbox.height / root.dpi
            if over > 0.02:
                figure.clear()
                board = _render(keyed(spare[0], spare[1] - over), figure)
    for bar in root.findobj(DrawingArea):
        # the end numbers of a colour bar stay beside it, clear of its title
        if numbers := [t for t in bar.get_children() if isinstance(t, Text)]:
            numbers[0].set_verticalalignment("bottom")
            numbers[-1].set_verticalalignment("top")
    for strip in figure.findobj(QuadMesh):
        # as vectors, these many cells are a large file with white lines in between
        if np.size(strip.get_array()) > 100:
            strip.set_rasterized(True)
    if isinstance(figure, Figure):
        # without a placeholder, savefig "restores" the style's constrained layout
        figure.set_layout_engine(PlaceHolderLayoutEngine(True, True))
    return board


def _key(ticks: list[float], number: str | Formatter = "{x:g}") -> dict[str, Any]:
    """An upright colour bar, the same in every heatmap."""
    return {
        "ticks": ticks, "width": 0.7, "height": 4, "tick_width": 0, "format": number,
        "title_fontproperties": {"size": 6},
    }  # fmt: skip


def _greys(count: int) -> list[str]:
    """A grey per condition, light to dark: colours are for the tiles."""
    return [to_hex(c) for c in colormaps["Greys"](np.linspace(0.4, 0.85, count))]
