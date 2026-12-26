"""Atomic plots, and panels put together from them.

A `Plot` is a recipe, as in ggplot2: it is drawn when it is shown, saved or
opened with `.ax`. That is why a panel can draw the same plot again at another
size.

A panel is made in this order:

1. Every plot says what size it wants; the figure is as large as the largest
   needs in every place, but a map gets no more than it can fill (`_natural`).
2. Every plot gets its place in the figure (`_place`) and is drawn there.
3. The page is laid out and the frames are lined up (`_arrange`).
4. A plot that places labels stopped in step 2 where it asked for its final size,
   by calling `canvas.draw()`. It is drawn again, in the frame it now has.
"""

import gzip
import io
import re
import string
import warnings
from base64 import b64decode, b64encode
from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property, partial, wraps
from inspect import signature
from pathlib import Path
from textwrap import fill
from typing import Any, Literal, NamedTuple, ParamSpec, cast

import matplotlib.pyplot as plt
import numpy as np
import oxipng
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.category import StrCategoryFormatter
from matplotlib.colors import to_hex, to_rgba_array
from matplotlib.figure import Figure, SubFigure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend import Legend
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter
from matplotlib.transforms import Bbox, ScaledTranslation
from PIL import Image

from bixverse_plots.look import GREY, INK

P = ParamSpec("P")
# gives the plot being drawn a figure for the size, in inches, it would like
Canvas = Callable[[float, float], Figure | SubFigure]

_STYLE = "bixverse_plots.nature"
_WIDTHS = {"column": 3.5, "page": 7.2}  # inches, as journals have them
_COUNT = r" \([\d,]+\)$"  # "NK (1,993)" is the same group as "NK"
_NUMBER = r"^\u2007*\d+  "  # "\u20073  NK" of a map with numbers is "NK" too
_GUTTER = 6 / 72  # inches between two plots, besides the 3 pt around each
_LEAST = 0.15  # inches; a frame smaller than this shows nothing
# entries in rows stand close, so that more of them fit into one
_ROWS = {"handletextpad": 0.5, "columnspacing": 1.0, "borderpad": 0}
# how oxipng may write a row: the others of its default never win on a plot
_FILTERS = [oxipng.RowFilter.NoOp, oxipng.RowFilter.Bigrams]
_canvas: ContextVar[Canvas] = ContextVar("canvas")


class _Sizes(NamedTuple):
    """One plot drawn on its own, to say what it needs in a panel."""

    size: tuple[float, float]  # without the legend at the right
    keys: dict[str, Any]  # name to legend handle
    fixed: bool  # a shape of its own
    wide: float  # of the legend at the right
    high: float  # of it and the keys under it
    widest: float  # of them
    movable: bool  # `.legend()` can move one of them
    said: frozenset[tuple[str, str]]  # name and look of every entry of its legends
    asks: bool  # places labels, so its final legend may differ
    moved: float  # height of the legends under or over it
    stacked: bool  # its legend is in the order of a stack, the top first
    beside: float  # width of what is outside a map's frame but no legend, as a bar


# a BaseException, so that no `except Exception` of a recipe catches it
class _Stop(BaseException):
    """Raised inside a recipe, to leave it once it has said what it needs."""


def _ruler(width: float, height: float) -> Figure | SubFigure:
    raise _Stop(width, height)


def _new_figure(width: float, height: float) -> Figure | SubFigure:
    """What a plot draws on: a figure of its own, or its part of a panel."""
    return _canvas.get()(width, height)


def _new_axes(width: float, height: float) -> Axes:
    return _new_figure(width, height).subplots()


def _facets(count: int, width: float, height: float, columns: int = 4) -> np.ndarray:
    """Axes for small multiples, each of the size given."""
    if columns < 1:
        raise ValueError("`ncol` must be 1 or more")
    columns = min(count, columns)
    rows = -(-count // columns)
    figure = _new_figure(width * columns, height * rows)
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    for unused in axes[count:]:
        figure.delaxes(unused)
    return axes[:count]


def _pack(png: bytes, **kwargs: Any) -> bytes:
    """The same pixels in fewer bytes, at about the speed of matplotlib's own PNG."""
    fast = oxipng.Deflaters.libdeflater(9)
    return oxipng.optimize_from_memory(png, filter=_FILTERS[:1], deflate=fast, **kwargs)


def _repacked(found: re.Match[bytes]) -> bytes:
    return b64encode(_pack(b64decode(found[0])))


def _rounded(found: re.Match[bytes]) -> bytes:
    """Coordinates to a thousandth of a point, where matplotlib writes a millionth."""
    return re.sub(rb"\d+\.\d{4,}", lambda n: b"%a" % round(float(n[0]), 3), found[0])


@dataclass(frozen=True, eq=False, repr=False)
class Plot:
    """One plot. Show it, save it, or put it in a panel.

    `a | b` or `a + b` puts two plots side by side and `a / b` one above the
    other; `panel` has more options. In a notebook a plot shows itself.
    """

    recipe: Callable[[], Any]
    texts: tuple[str | None, str | None] = (None, None)
    edits: tuple[Callable[[Any], object], ...] = ()
    inches: tuple[float, float | None] | None = None
    quiet: bool = False  # its legend is said by another plot of the panel

    @beartype
    def title(self, title: str, subtitle: str | None = None) -> "Plot":
        """The plot with a bold title, and a grey line under it.

        Neither is wrapped: break a long one with `\\n`.
        """
        return replace(self, texts=(title, subtitle))

    @beartype
    def size(
        self,
        width: float | int | Literal["column", "page"],
        height: float | int | None = None,
    ) -> "Plot":
        """The plot at another size, in inches, without its title.

        Args:
            width: Inches, or `"column"` (3.5) or `"page"` (7.2) of a journal.
            height: Inches. Left out, the plot keeps the height it would have, but
                maps of a panel that get narrower get lower too.
        """
        wide = _WIDTHS[width] if isinstance(width, str) else float(width)
        if wide <= 0 or (height is not None and height <= 0):
            raise ValueError("A size must be above 0")
        return replace(self, inches=(wide, None if height is None else float(height)))

    @beartype
    def edit(self, change: Callable[[Any], object]) -> "Plot":
        """The plot with a change to its axes, which panels keep.

        Args:
            change: Gets what `.ax` gives.

        Examples:
            >>> plot.edit(
            ...     change=lambda ax: ax.set_xlabel(
            ...         "log2 FC, stim over ctrl"
            ...     )
            ... )
        """
        return replace(self, edits=(*self.edits, change))

    @beartype
    def each(self, change: Callable[[Axes], object]) -> "Plot":
        """The same change to every axes, of every plot in a panel.

        Heatmaps drawn by Marsilea are left alone.

        Examples:
            >>> (volcano_1 | volcano_2).each(
            ...     change=lambda a: a.set_xlim(-8, 8)
            ... )
        """
        return self.edit(lambda drawn: [change(ax) for ax in _axes_of(drawn)])

    @beartype
    def legend(self, loc: str | tuple[float, float], **kwargs: Any) -> "Plot":
        """The plot with its legend placed by the options of matplotlib's `legend`.

        A legend wider than its plot folds into more rows. Below or above the plot
        it takes as many columns as fit, and `ncols` is the most it gets. Without
        this, a legend at the right that would take more than half of the width of
        its plot, or be taller than a map beside it, goes below the plot.

        Colour bars and the keys of a heatmap stay where they are. A legend placed
        here stays with its plot in `bp.panel(legend=...)`, which places the
        shared one.

        Args:
            loc: As in matplotlib. One that starts with `"outside"`, such as
                `"outside lower center"`, puts the legend beside the whole plot.
            **kwargs: Such as `ncols` and `bbox_to_anchor`.

        Examples:
            >>> # in as many rows as needed
            >>> plot.legend(loc="outside lower center")
            >>> plot.legend(
            ...     loc="outside lower center", ncols=2
            ... )
        """
        return self.edit(partial(_move_legends, options={"loc": loc} | kwargs))

    @property
    def ax(self) -> Any:
        """The matplotlib axes.

        An array of axes for a plot with several, the Marsilea board of a
        heatmap and a list for a panel. Changes made here show in `save`, but a
        panel draws the plot anew: use `edit` for those.
        """
        return self._drawn[1]

    @property
    def figure(self) -> Figure:
        """The matplotlib figure.

        Write it with `save`. Its own `savefig` knows the look, such as the font
        and editable PDF text, only inside
        `plt.style.context("bixverse_plots.nature")`.
        """
        return self._drawn[0]

    @beartype
    def save(
        self,
        path: str | Path,
        width: float | int | Literal["column", "page"] | None = None,
        height: float | int | None = None,
        layout: Literal["constrained", "compressed", "tight"] | None = None,
        **kwargs: Any,
    ) -> None:
        """Write the plot to a file; the ending sets the format.

        A PNG is packed by oxipng, a third smaller or so with the same pixels. JPEG XL
        (`figure.jxl`) is lossless too, but few programs and no journals take it
        yet; it needs `pip install imagecodecs`.

        Args:
            path: For instance `figure.pdf`, with text that stays editable.
            width: Inches of the file, or `"column"` (3.5) or `"page"` (7.2).
            height: Inches of the file, a title included.
            layout: A layout engine of matplotlib instead of ours. `"tight"` is
                for single plots: it cuts off parts of a panel.
            **kwargs: Passed to `matplotlib.figure.Figure.savefig`.

        With `width`, `height` or `layout` the plot is drawn anew, so make changes
        with `.edit`: those made by hand on `.ax` are not in that file.

        Examples:
            >>> plot.save(
            ...     path="figure.pdf",
            ...     width=10,
            ...     height=8,
            ... )
        """
        if layout == "tight" and isinstance(self, Panel):
            raise ValueError('`layout="tight"` cuts off parts of a panel; leave it out')
        plot = self
        if width is not None or height is not None:
            wide, tall = self.inches or (self.figure.get_figwidth(), None)
            if height is not None:
                tall = height - self._head(False)
            plot = self.size(width=wide if width is None else width, height=tall)
        if layout:
            plot = replace(plot)  # drawn anew, so this one keeps ours
            with plt.style.context(_STYLE):
                plot.figure.set_layout_engine(layout)
        kind = (kwargs.pop("format", None) or Path(path).suffix[1:]).lower()
        if not kind:  # as matplotlib does
            kind = plt.rcParams["savefig.format"]
            path = f"{str(path).rstrip('.')}.{kind}"
        # in memory first, so that a save that fails leaves an old file as it was
        with plt.style.context(_STYLE):
            drawn_as = {"jxl": "png", "svgz": "svg"}.get(kind, kind)
            plot.figure.savefig(file := io.BytesIO(), format=drawn_as, **kwargs)
        data = file.getvalue()
        if kind == "png":
            data = oxipng.optimize_from_memory(data, filter=_FILTERS)
        elif drawn_as == "svg":
            data = re.sub(rb'(?<=base64,\n)[^"]+', _repacked, data)
            data = re.sub(rb' [dxy]="[^"]+"', _rounded, data)
            data = gzip.compress(data) if kind == "svgz" else data
        elif kind == "jxl":
            from imagecodecs import jpegxl_encode

            pixels = np.asarray(Image.open(file))
            if pixels[..., 3].min() == 255:
                pixels = pixels[..., :3].copy()  # opaque; copied for its row order
            # 0: on every core
            data = jpegxl_encode(pixels, lossless=True, effort=7, numthreads=0)
        Path(path).write_bytes(data)

    def __or__(self, other: "Part") -> "Panel":
        return _join(self, other, "|")

    def __ror__(self, other: "Part") -> "Panel":
        return _join(other, self, "|")

    def __truediv__(self, other: "Part") -> "Panel":
        return _join(self, other, "/")

    def __rtruediv__(self, other: "Part") -> "Panel":
        return _join(other, self, "/")

    __add__ = __or__
    __radd__ = __ror__

    def _repr_png_(self) -> tuple[bytes, dict[str, int]]:
        file = io.BytesIO()
        with plt.style.context(_STYLE):
            raw = {"compress_level": 0}  # `_pack` does it
            self.figure.savefig(file, format="png", dpi=200, pil_kwargs=raw)
        return _pack(file.getvalue()), {"width": round(96 * self.figure.get_figwidth())}

    @cached_property
    def _drawn(self) -> tuple[Figure, Any]:
        head = self._head(False)
        pages: list[Figure] = []

        def page(width: float, height: float) -> Figure | SubFigure:
            width, height = self._sized(width - self._freed, height + self._under_it())
            pages.append(_blank(width, height + head))
            pages[0].set_layout_engine(_Steady())
            pages[0].canvas.draw = partial(_measure, pages[0])
            return _heading(pages[0], head, None, *self.texts)

        with plt.style.context(_STYLE):
            drawn = self._run(page)
            for change in self.edits:
                change(drawn)
        del pages[0].canvas.draw
        # a legend that takes more than it leaves goes under the plot
        *_, widest, movable = _taken(drawn)
        if movable and 2 * widest > pages[0].get_figwidth():
            return self.legend("outside lower center")._drawn
        return pages[0], drawn

    def _run(self, canvas: Canvas) -> Any:
        """Draw on what `canvas` gives."""
        token = _canvas.set(canvas)
        try:
            return self.recipe()
        finally:
            _canvas.reset(token)

    def _sized(self, width: float, height: float) -> tuple[float, float]:
        """The size without the heading: from `.size`, or else the one given."""
        wide, high = self.inches or (width, None)
        return wide, high or height

    @cached_property
    def _wants(self) -> tuple[float, float]:
        """The size the recipe asks for. It runs up to there."""
        try:
            self._run(_ruler)
        except _Stop as asked:
            return asked.args
        raise AssertionError("a plot must ask for a figure before it draws")

    @cached_property
    def _bare(self) -> "_Sizes":
        """What a panel needs to know before it draws."""
        place = _Place(self, _blank(1, 1))
        place.paint()
        width, height = place.figure.bbox.size / place.figure.dpi
        axes = list(_axes_of(place.drawn))
        fixed = bool(axes) and all(map(_fixed_shape, axes))
        wide, high, widest, movable = _taken(place.drawn)
        return _Sizes(
            (width - wide, height),
            _keys(place.drawn),
            fixed,
            wide,
            high,
            widest,
            movable,
            _said(place.drawn),
            place.asks,
            _moved(place.drawn, place.figure),
            any(k.get_gid() == "stacked" for ax in axes if (k := _colour_key(ax))),
            _beside_frame(axes) if fixed else 0,
        )

    @cached_property
    def _freed(self) -> float:
        """Inches of width a legend gave up when an edit put it under or over."""
        if self.inches or not (self.edits and self._bare.moved):
            return 0
        return max(replace(self, edits=())._bare.widest - self._bare.widest, 0)

    def _under_it(self, place: float | None = None) -> float:
        """Inches of the legends that an edit put under or over the plot.

        In a `place` of another width they fold into other rows.
        """
        if not self.edits:
            return 0
        high = self._bare.moved
        if not (high and (place or self._freed)):
            return high
        place = place or self._wants[0] - self._freed
        folds = self.__dict__.setdefault("_folds", {})  # each is a draw
        if place not in folds:
            folds[place] = replace(self, inches=(place, None))._bare.moved
        return folds[place]

    def _crowds(self, place: float) -> bool:
        """Whether the right legend takes more of `place` inches than it leaves."""
        sizes = self._bare
        # a map there is about as high as the legend leaves it wide
        tall = sizes.fixed and sizes.high > place - sizes.widest
        crowded = 2 * sizes.widest > place or tall
        return sizes.movable and not self.quiet and crowded

    def _fitted(self, place: float) -> "Plot":
        """With a legend that would crowd it under the plot."""
        return self.legend("outside lower center") if self._crowds(place) else self

    @property
    def _fixed(self) -> bool:
        """Whether it has a shape of its own, as a map, and cannot be stretched."""
        return self._bare.fixed

    @property
    def _tall(self) -> float:
        """Inches of height that a map cannot go under, for the legend beside it."""
        high = 0 if self.quiet else self._bare.high
        return high + 0.3 if high else 0  # and its own title

    def _head(self, lettered: bool) -> float:
        """Inches above the plot for its letter, title and grey line."""
        title, subtitle = (text or "" for text in self.texts)
        # a further line takes 1.2 times the size of its text
        more = 9 * title.count("\n") + 7.2 * subtitle.count("\n")
        return ((23 if subtitle else 14 if title or lettered else 0) + more) / 72

    def _top(self, lettered: bool) -> float:
        """The heading that is in line with those of the plots beside it."""
        return self._head(lettered)

    def _natural(self, bare: bool, lettered: bool, top: float) -> tuple[float, float]:
        """The size without the heading; `bare` is without the legend."""
        width, height = self._bare.size if bare or self.quiet else self._wants
        grown = width - self._freed, height + self._under_it()
        return grown if bare else self._sized(*grown)

    def _place(
        self, page: "_Page", part: Any, head: float, bare: bool, top: float
    ) -> "_Place | list":
        """Take a place on the page; it is drawn once every plot has one."""
        letter = next(page.letters, None)
        figure = _heading(part, head, letter, *self.texts)
        page.places.append(_Place(self, figure, bare or self.quiet, letter))
        return page.places[-1]


@dataclass(frozen=True, eq=False, repr=False)
class Panel(Plot):
    """Several plots in one figure. Made with `panel`, `a | b`, `a + b` or `a / b`."""

    plots: tuple[Plot, ...] = ()
    spots: tuple[tuple[slice, slice], ...] = ()  # rows and columns of each plot
    shape: tuple[int, int] = (1, 1)  # rows and columns of places, empty ones too
    widths: tuple[float, ...] | None = None
    heights: tuple[float, ...] | None = None
    letters: Literal["a", "A"] | None = "a"
    gathered: Literal["right", "bottom"] | None = None
    share: Literal["x", "y"] | None = None
    joined: Literal["|", "/"] | None = None  # the operator that made it

    @beartype
    def each(self, change: Callable[[Axes], object]) -> Plot:
        """The same change to every axes, of every plot in the panel.

        Heatmaps drawn by Marsilea are left alone.

        Examples:
            >>> (volcano_1 | volcano_2).each(
            ...     change=lambda a: a.set_xlim(-8, 8)
            ... )
        """
        if self.edits:  # those came first
            return super().each(change)
        # as edits of the plots, so that labels are placed for the new limits
        return replace(self, plots=tuple(p.each(change) for p in self.plots))

    @cached_property
    def _drawn(self) -> tuple[Figure, Any]:
        small, large = string.ascii_lowercase, string.ascii_uppercase
        letters = {"a": small, "A": large, None: ""}[self.letters]
        head = self._head(False)
        with plt.style.context(_STYLE):
            panel = self
            if not (self.gathered or self.edits):
                once = self._once()
                wide = (self.inches or once._natural(False, bool(letters), 0))[0]
                panel = once._under(bool(letters))._fitted(wide)
            for _ in range(3):  # again if a shared legend turns out to need numbers
                width, height = panel._natural(False, bool(letters), 0)
                page = _Page(_blank(width, height + head), iter(letters), bool(letters))
                tree = panel._place(page, page.figure, head, False, 0)
                _draw(page)
                if not any([p._as_drawn(places) for p, places in page.gathered]):
                    break
            drawn = panel._gather(tree)
            if page.edited:
                _arrange(page)
            # an outer panel comes last, and has the axes of the inner ones
            for which, group in reversed(list(page.sharing())):
                _link(which, group)
        return page.figure, drawn

    def _leaves(self) -> Iterator[Plot]:
        """Every plot in it whose legend may be written by another."""
        for plot in self.plots:
            if not isinstance(plot, Panel):
                yield plot
            elif not (plot.gathered or plot.edits):  # edits may want the legends
                yield from plot._leaves()

    def _once(self) -> "Panel":
        """The panel with every legend written once."""
        sizes = [plot._bare for plot in self._leaves()]
        repeats = iter([_repeats(i, sizes) for i in range(len(sizes))])

        def silenced(panel: Panel) -> Panel:
            plots = tuple(
                (plot if plot.gathered or plot.edits else silenced(plot))
                if isinstance(plot, Panel)
                else replace(plot, quiet=True)
                if next(repeats)
                else plot
                for plot in panel.plots
            )
            return replace(panel, plots=plots)

        return silenced(self)

    def _under(self, lettered: bool) -> "Panel":
        """With the legend under the plots, if beside a map it would leave too little.

        That is a panel made narrower than it wants to be, with a single legend that
        would crowd its map.
        """
        if (
            not self.inches
            or self.inches[0]
            >= replace(self, inches=None)._natural(False, lettered, 0)[0]
        ):
            return self
        keyed = [p for p in self._leaves() if p._bare.keys and not p.quiet]
        if len(keyed) != 1 or not keyed[0]._fixed:
            return self
        crowded = keyed[0]._crowds(self.inches[0] / self.shape[1] - _GUTTER)
        return replace(self, gathered="bottom") if crowded else self

    def _fitted(self, place: float) -> "Panel":
        if self.gathered or self.edits:
            return self
        widths = self.widths or (1,) * self.shape[1]
        plots = tuple(
            plot._fitted(place * sum(widths[across]) / sum(widths) - _GUTTER)
            for plot, (_, across) in zip(self.plots, self.spots, strict=True)
        )
        return replace(self, plots=plots)

    def _gather(self, tree: Any) -> list:
        """What `.ax` gives: a list for every panel, with its edits made."""
        drawn = [
            plot._gather(part) if isinstance(plot, Panel) else part.drawn
            for plot, part in zip(self.plots, tree, strict=True)
        ]
        for change in self.edits:
            change(drawn)
        return drawn

    @cached_property
    def _legend(self) -> dict[str, Any]:
        """Name to legend handle over all plots."""
        keys: dict[str, Any] = {}
        shades: dict[str, str] = {}
        for plot in self.plots:
            if not isinstance(plot, Panel):
                new = plot._bare.keys
                if self.gathered == "bottom" and plot._bare.stacked:
                    new = dict(reversed(new.items()))
            else:  # one with a legend of its own keeps it
                new = {} if plot.gathered else plot._legend
            for name, handle in new.items():
                keys.setdefault(name, handle)
                bare, shade = re.sub(_NUMBER, "", name), _colour(handle)
                if shades.setdefault(bare, shade) != shade:
                    raise ValueError(
                        f"{bare} has two colours; give the plots the same `lineages` "
                        "or `colours`"
                    )
        return keys

    def _as_drawn(self, places: list["_Place"]) -> bool:
        """Give the legend the numbers that maps were drawn with; say if that is new.

        A map decides on numbers in boxes by its final size, after the legend is made.
        """
        names = [name for place in places for name in place.names]
        names.sort(key=lambda name: bool(re.match(_NUMBER, name)))  # numbers win
        said = {re.sub(_NUMBER, "", name): name for name in names}
        keys = self._legend
        new = {said.get(re.sub(_NUMBER, "", n), n): key for n, key in keys.items()}
        self.__dict__["_legend"] = new
        return list(new) != list(keys)

    @property
    def _fixed(self) -> bool:
        return all(plot._fixed for plot in self.plots)

    @property
    def _tall(self) -> float:
        high = self.shape[0] * max(plot._tall for plot in self.plots)
        return 0 if self.gathered else high

    def _head(self, lettered: bool) -> float:
        return super()._head(False)  # the letters are with its plots

    def _top(self, lettered: bool) -> float:
        if self._head(False):  # the headings of its plots are under its own
            return 0
        rows = [row.start for row, _ in self.spots]
        return max(
            plot._top(lettered)
            for plot, row in zip(self.plots, rows, strict=True)
            if row == 0
        )

    def _grid(
        self,
        bare: bool,
        lettered: bool,
        top: float,
        room: tuple[float, float] | None = None,
        fill: bool = True,
    ) -> tuple[list[tuple[float, float]], list[float], list[float]]:
        """The headings, rows and columns, in inches, of its own size or of `room`.

        `top` is the heading of what is beside this panel, so that all plots of
        `a | b | c` start at one line. A plot has a pair of headings: above it, and
        in line with it further down, if it is a panel without a title.
        """
        rows = [row.start for row, _ in self.spots]
        tops = {0: top}
        for plot, row in zip(self.plots, rows, strict=True):
            tops[row] = max(tops.get(row, 0), plot._top(lettered))
        heads = [
            (plot._head(False), 0 if plot._head(False) else tops[row])
            if isinstance(plot, Panel)
            else (tops[row], 0)
            for plot, row in zip(self.plots, rows, strict=True)
        ]
        sizes = [
            plot._natural(bare, lettered, inner)
            for plot, (_, inner) in zip(self.plots, heads, strict=True)
        ]
        n_rows, n_columns = self.shape
        if room:
            wide, high = room[0] / n_columns, room[1] / n_rows
        else:  # of one place
            wide = max(
                width / (across.stop - across.start)
                for (width, _), (_, across) in zip(sizes, self.spots, strict=True)
            )
            high = max(
                (height + head) / (down.stop - down.start)
                for (_, height), (head, _), (down, _) in zip(
                    sizes, heads, self.spots, strict=True
                )
            )
            # where a legend left the right of a map, the bar of another needs room
            if any(not isinstance(p, Panel) and p._freed for p in self.plots):
                maps = [
                    (w, p._bare.beside + w - p._bare.size[0] + p._freed)
                    for p, (w, _), (_, x) in zip(
                        self.plots, sizes, self.spots, strict=True
                    )
                    if not isinstance(p, Panel) and p._fixed and x.stop - x.start == 1
                ]
                frame = max((w - out for w, out in maps), default=0)
                wide = max(wide, frame + max((out for _, out in maps), default=0))
        # per plot: its places, whether its shape is fixed, its size, the width of
        # its legend, which does not grow with it, its heading and its least height
        plots = []
        for plot, spot, (width, height), (head, _) in zip(
            self.plots, self.spots, sizes, heads, strict=True
        ):
            legend = (
                0.0
                if bare or isinstance(plot, Panel) or plot.quiet
                else width - plot._bare.size[0] + plot._freed
            )
            tall = 0.0 if bare else plot._tall
            below = 0 if isinstance(plot, Panel) else plot._under_it()
            plots.append((*spot, plot._fixed, width, height, legend, head, tall, below))

        rows = _tracks(high, n_rows, self.heights)  # for now: as if all were free
        columns = _tracks(
            wide,
            n_columns,
            self.widths,
            [
                (x, w, (w - key) * most / (h - low) + key if fixed else np.inf)
                for y, x, fixed, w, h, key, head, _, low in plots
                for most in [sum(rows[y]) - head - low]
            ],
            room is not None,
        )
        if self.widths is None:
            # plots of one size without their legends, as two of a kind, keep it
            alike = len(self.plots) > 1 and not any(
                isinstance(plot, Panel) or plot._fixed for plot in self.plots
            )
            alike = alike and len({p._bare.size for p in self.plots}) == 1
            _level(
                columns,
                [  # a panel inside keeps its columns as they are
                    (x, False, w, 0)
                    if isinstance(plot, Panel)
                    else (x, fixed or alike, w, key + plot._bare.beside)
                    for plot, (_, x, fixed, w, _, key, *_) in zip(
                        self.plots, plots, strict=True
                    )
                ],
                alike,
            )
        # a legend under a plot folds to the width that its column came out with
        for i, (plot, (down, across)) in enumerate(
            zip(self.plots, self.spots, strict=True)
        ):
            *key, height, legend, head, tall, was = plots[i]
            if was and not isinstance(plot, Panel):
                below = plot._under_it(sum(columns[across]) - _GUTTER)
                height += below - was
                plots[i] = (*key, height, legend, head, tall, below)
                if not fill:  # more rows of it make the figure higher
                    high = max(high, (height + head) / (down.stop - down.start))
        rows = _tracks(
            high,
            n_rows,
            self.heights,
            [
                (
                    y,
                    min(h, low) + head,
                    low + head if fixed else np.inf,
                )
                for y, x, fixed, w, h, key, head, tall, below in plots
                for scale in [(sum(columns[x]) - key) / (w - key) if fixed else 1]
                for low in [max(tall, (h - below) * scale + below)]
            ],
            room is not None and fill,
        )
        return heads, rows, columns

    def _natural(self, bare: bool, lettered: bool, top: float) -> tuple[float, float]:
        keys = self._legend if self.gathered else {}
        _, rows, columns = self._grid(bare or bool(keys), lettered, top)
        width, height = sum(columns), sum(rows)
        if keys and self.gathered == "right":
            width += _strip(keys, "right", height)
        elif keys:
            height += _strip(keys, "bottom", width)
        wide, high = self.inches or (width, None)
        if wide < width and not high:  # maps that get narrower get lower
            side, under = width - sum(columns), height - sum(rows)
            room = wide - side, sum(rows)
            narrow = self._grid(bare or bool(keys), lettered, top, room, False)
            height = under + sum(narrow[1])
        return self._sized(width, height)

    def _place(
        self, page: "_Page", part: Any, head: float, bare: bool, top: float
    ) -> "_Place | list":
        page.edited |= bool(self.edits)
        page.uneven |= self.widths is not None or self.heights is not None
        figure = _heading(part, head, None, *self.texts)
        if self.gathered and self._legend:
            figure = _beside(figure, self._legend, self.gathered)
            bare = True
        dpi = page.figure.dpi
        room = figure.bbox.width / dpi, figure.bbox.height / dpi
        heads, rows, columns = self._grid(bare, page.lettered, top, room)
        grid = figure.add_gridspec(
            len(rows),
            len(columns),
            width_ratios=columns,
            height_ratios=rows,
            # matplotlib takes a share of the page, over the rows or columns
            wspace=_GUTTER * len(columns) / page.figure.get_figwidth(),
            hspace=_GUTTER * len(rows) / page.figure.get_figheight(),
        )
        first = len(page.places)
        tree = []
        for plot, spot, (head, inner) in zip(
            self.plots, self.spots, heads, strict=True
        ):
            below = figure.add_subfigure(grid[spot])
            tree.append(plot._place(page, below, head, bare, inner))
            if not isinstance(plot, Panel):
                down, across = spot
                page.places[-1].span = (
                    down.stop - down.start,
                    across.stop - across.start,
                )
        if self.share:
            page.share(self.share, page.places[first:])
        if self.gathered:
            page.gathered.append((self, page.places[first:]))
        return tree


@dataclass(eq=False)
class _Place:
    """Where one plot is drawn, and what was drawn there."""

    plot: Plot
    figure: Any  # under the heading
    bare: bool = False  # its legend goes elsewhere
    letter: str | None = None
    drawn: Any = None
    asks: bool = False  # places labels, for which it needs its final frame
    settled: list[tuple[Bbox, Any, Any]] | None = None  # that frame, and its limits
    names: list[str] = field(default_factory=list)  # of the legend taken off it
    span: tuple[int, int] = (1, 1)  # rows and columns of places it takes

    def paint(self) -> None:
        """Draw the plot, or as far as it gets without its final frame."""
        root = self.figure.get_figure(root=True)
        self.figure.clear()
        self.drawn = None

        def canvas(width: float, height: float) -> Figure | SubFigure:
            if self.figure is root:  # a page of its own, as large as it likes
                root.set_size_inches(*self.plot._sized(width, height))
            return self.figure

        def draw() -> None:
            if self.settled is None:
                raise _Stop
            self.hold()
            _measure(self.figure)

        root.canvas.draw = draw
        try:
            self.drawn = self.plot._run(canvas)
            for change in self.plot.edits:
                change(self.drawn)
        except _Stop:
            self.asks = True
            if self.drawn is None:  # all there but the labels
                self.drawn = self.figure.axes[0]
                # an edit may take room or set limits; one of the labels fails, and
                # is made when they are there
                with suppress(Exception, _Stop):
                    for change in self.plot.edits:
                        change(self.drawn)
        finally:
            del root.canvas.draw
        for ax in self.figure.axes:
            # a fixed shape sits close to its heading, not in the middle of its place
            corner = {"C": "NW", "W": "NW", "E": "NE"}
            ax.set_anchor(corner.get(str(ax.get_anchor()), ax.get_anchor()))
        if self.bare:
            self.names = list(_keys(self.drawn))
            for ax in _axes_of(self.drawn):
                if legend := _colour_key(ax):
                    legend.remove()

    def settle(self) -> None:
        """Keep the frames and limits as they are, for the next time it is drawn."""
        self.settled = [
            (ax.get_position(original=True), ax.get_xlim(), ax.get_ylim())
            for ax in self.figure.axes
        ]

    def hold(self) -> None:
        """Give the axes the frames and limits that were kept."""
        kept = zip(self.figure.axes, self.settled or [], strict=False)
        for ax, (box, xlim, ylim) in kept:
            _put(ax, box)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

    def moved(self) -> bool:
        """Whether a frame is no longer what it was when it was settled."""
        return any(
            not np.allclose(ax.get_position(original=True), box, atol=2e-3)
            for ax, (box, *_) in zip(self.figure.axes, self.settled or [], strict=False)
        )

    def frames(self) -> np.ndarray:
        """x0, y0, x1, y1 in pixels of every frame that lines up with others."""
        if _is_board(self.drawn):
            axes = np.ravel(self.drawn.get_main_ax()).tolist()  # the tiles
        else:  # a map has no frame to see, and a fixed shape would shrink both ways
            axes = [
                ax for ax in _axes_of(self.drawn) if ax.axison and not _fixed_shape(ax)
            ]
        return np.array([_pixels(ax).extents for ax in axes]).reshape(-1, 4)

    def lacks(self) -> bool:
        """Whether the plot needs more width or height."""
        dpi = self.figure.dpi
        place = self.figure.bbox
        if _is_board(self.drawn):  # its tiles stop shrinking, then all is squeezed
            wants = np.array(self.drawn.layout.get_figure_size())
            short = wants > 1.1 * place.size / dpi
        else:
            frames = np.array([_pixels(ax).size for ax in self.figure.axes])
            drawn = Bbox.union(
                [
                    box
                    for ax in self.figure.axes
                    if (box := ax.get_tightbbox(for_layout_only=True))
                ]
                + [legend.get_window_extent() for legend in self.figure.legends]
            )
            over = np.maximum(place.p0 - drawn.p0, drawn.p1 - place.p1)
            short = (frames.min(axis=0) < _LEAST * dpi) | (over > 0.02 * dpi)
        return bool(short.any())


@dataclass(eq=False)
class _Page:
    """The figure of a panel, with a place for each of its plots."""

    figure: Figure
    letters: Iterator[str]
    lettered: bool
    places: list[_Place] = field(default_factory=list)
    shared: list[tuple[str, list[_Place]]] = field(default_factory=list)
    edited: bool = False  # by an edit of a panel, not of a plot
    uneven: bool = False  # by `widths` or `heights`
    gathered: list[tuple[Panel, list[_Place]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # run by hand, or it would undo the lining up with every draw
        self.layout: Any = self.figure.get_layout_engine()
        self.figure.set_layout_engine("none")

    def lay_out(self) -> list[_Place]:
        """Give every axes the room that its labels leave, and say who lacks some."""
        short = self.places
        with warnings.catch_warnings():
            # that something does not fit: we say it with a name
            warnings.simplefilter("ignore", UserWarning)
            for _ in range(2):
                self.layout.execute(self.figure)
                short = [place for place in short if place.lacks()]
                if not short:
                    break
                # a map is smaller than its room, from which matplotlib measured
                for ax in (ax for place in short for ax in place.figure.axes):
                    _put(ax, ax.get_position())
        return short

    def share(self, which: Literal["x", "y"], places: list[_Place]) -> None:
        """Note which plots are in one column, or row, and so share an axis."""
        lines: dict[tuple[int, ...], list[_Place]] = {}
        for place in places:
            x0, y0, x1, _ = place.figure.bbox.extents.round().astype(int).tolist()
            # the headings of a row may differ, so its lower edge says it
            lines.setdefault((x0, x1) if which == "x" else (y0,), []).append(place)
        self.shared += [(which, line) for line in lines.values()]

    def sharing(self) -> Iterator[tuple[str, list[Axes]]]:
        """The axes that share one, of the plots that have a single axes to see."""
        for which, places in self.shared:
            drawn = [list(_axes_of(place.drawn)) for place in places]
            group = [axes[0] for axes in drawn if len(axes) == 1 and axes[0].axison]
            if len(group) > 1:
                yield which, group


class _Steady(ConstrainedLayoutEngine):
    """Lays out the same way every time.

    Matplotlib starts from the frames of the last time, so that each `save` would
    move them a little.
    """

    def execute(self, fig: Figure) -> None:
        for ax in fig.axes:
            if ax.get_in_layout() and (spec := ax.get_subplotspec()):
                _put(ax, spec.get_position(cast("Figure", ax.figure)))
        super().execute(fig)
        # again from what came out: a map is smaller than its room, and a colour
        # bar is as wide as a share of its axes, so matplotlib measured them wrong
        for ax in fig.axes:
            _put(ax, ax.get_position())
        super().execute(fig)


def _fixed_shape(ax: Axes) -> bool:
    return ax.get_aspect() != "auto" or bool(ax.get_box_aspect())


def _tracks(
    share: float,
    count: int,
    given: tuple[float, ...] | None,
    needs: Sequence[tuple[slice, float, float]] = (),
    fill: bool = False,
) -> list[float]:
    """The size of every row or column: `share` inches, or less if no plot can fill it.

    None gets less than the own size of its plots, where there is that much.

    Args:
        share: Inches of one of them.
        count: How many there are.
        given: `widths` or `heights`, which win.
        needs: For every plot the rows or columns it is in, its size there and the
            most that it can fill.
        fill: Whether the others take what one does not, to keep the total.
    """
    if given is not None:
        return [share * count * part / sum(given) for part in given]
    sizes = []
    for i in range(count):
        here = [(x.stop - x.start, n, m) for x, n, m in needs if x.start <= i < x.stop]
        own = max((need / span for span, need, _ in here), default=0)
        # a map over several says what each needs; a free plot over several does not
        alone = max(
            (most / span for span, _, most in here if span == 1 or most < np.inf),
            default=np.inf,
        )
        sizes.append(min(share, max(own, alone)))
    if fill and (free := [i for i, size in enumerate(sizes) if size == share]):
        extra = (share * count - sum(sizes)) / len(free)
        for i in free:
            sizes[i] += extra
    return sizes


def _level(
    columns: list[float],
    needs: Sequence[tuple[slice, bool, float, float]],
    always: bool,
) -> None:
    """Give maps of a narrow panel the same width, whatever their legends take.

    `needs` is per plot its columns, whether it is a map, its width and that of its
    legend. Columns with anything but maps in them stay as they are. Plots of one
    kind are levelled `always`.
    """
    own: dict[int, tuple[float, float]] = {}
    other: set[int] = set()
    for x, fixed, width, key in needs:
        if fixed and x.stop - x.start == 1:
            wide, most = own.get(x.start, (0, 0))
            own[x.start] = max(wide, width), max(most, key)
        elif x.stop - x.start == 1:  # one over several columns leaves them free
            other.add(x.start)
    here = [i for i in own if i not in other]
    if not (always or any(columns[i] < own[i][0] - 0.01 for i in here)):
        return
    each = sum(columns[i] - own[i][1] for i in here) / len(here)
    if each > 0:
        for i in here:
            columns[i] = own[i][1] + each


def _beside_frame(axes: list[Axes]) -> float:
    """Inches taken beside the frames by anything but the legend of their colours."""
    most = 0.0
    for ax in axes:
        ax.apply_aspect()
        colours = _colour_key(ax)
        others = [a for a in ax.get_default_bbox_extra_artists() if a is not colours]
        if box := ax.get_tightbbox(bbox_extra_artists=others):
            wide = box.width - ax.get_window_extent().width
            most = max(most, wide / cast("Figure", ax.figure).dpi)
    return float(most)


def _level_maps(places: list["_Place"], uneven: bool) -> None:
    """One size for the maps on a page, of which one may have a title or legend.

    A map over more places stays larger, and with places made `uneven` on purpose
    only those of one size are alike. Maps of one row end at one line.
    """
    alike: dict[tuple[int, ...], dict[int, list[Axes]]] = {}
    for place in places:
        axes = list(_axes_of(place.drawn))
        if len(axes) == 1 and _fixed_shape(axes[0]) and not axes[0].axison:
            _, bottom, width, height = place.figure.bbox.bounds
            size = (round(width), round(height)) if uneven else ()
            rows = alike.setdefault((*place.span, *size), {})
            rows.setdefault(round(bottom), []).append(axes[0])
    for rows in alike.values():
        maps = [ax for row in rows.values() for ax in row]
        for ax in maps:
            ax.apply_aspect()  # a map limited by its width is lower than its room
        high = min(ax.get_window_extent().height for ax in maps)
        for row in rows.values():
            boxes = [_pixels(ax) for ax in row]
            low = min(box.y1 for box in boxes) - high
            level = low >= max(box.y0 for box in boxes) - 1  # no legend in the way
            for ax, box in zip(row, boxes, strict=True):
                y0 = low if level else box.y1 - high
                inside = cast("SubFigure", ax.figure).transSubfigure.inverted()
                box = Bbox([[box.x0, y0], [box.x1, y0 + high]])
                _put(ax, Bbox(inside.transform(box.get_points())))


def _repeats(i: int, sizes: list["_Sizes"]) -> bool:
    """Whether another legend says all that legend `i` says.

    Of two that are the same the later one stays, and one with counts before one
    without. One of a plot that places labels goes only for another such plot.
    """

    def names(legend: frozenset[tuple[str, str]]) -> set[tuple[str, str]]:
        return {(re.sub(_COUNT, "", name), look) for name, look in legend}

    mine = sizes[i].said
    return bool(mine) and any(
        (sizes[j].asks or not sizes[i].asks)
        and (
            (j > i and size.said == mine)
            or (
                size.said != mine
                and names(size.said) == names(mine)
                and names(mine) == mine
            )
        )
        for j, size in enumerate(sizes)
    )


def _said(drawn: Any) -> frozenset[tuple[str, str]]:
    """Name, with counts, and look of every entry of the legends of a plot."""

    def look(legend: Legend, handle: Any) -> str:
        line = getattr(handle, "get_linestyle", str)()
        mark = getattr(handle, "get_marker", str)()
        return f"{legend.get_title().get_text()} {_colour(handle)} {line} {mark}"

    return frozenset(
        (name, look(legend, handle))
        for ax in _axes_of(drawn)
        if (legend := _colour_key(ax))
        for name, handle in _entries(legend)
    )


def _moved(drawn: Any, figure: Any) -> float:
    """Inches of height of the legends that were put under or over a plot."""
    dpi = figure.figure.dpi
    boxes = [
        legend.get_window_extent()
        for legend in figure.legends
        if getattr(legend, "_outside_loc", None) in ("lower", "upper")  # no getter
    ]
    for ax in _axes_of(drawn):
        legend = ax.get_legend()
        if legend is not None and legend.get_gid() == "own":
            box, frame = legend.get_window_extent(), ax.get_window_extent()
            if box.y1 <= frame.y0 + 1 or box.y0 >= frame.y1 - 1:
                boxes.append(box)
    return float(sum(box.height for box in boxes) / dpi + 0.05) if boxes else 0


def _blank(width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height))
    FigureCanvasAgg(figure)
    return figure


def _measure(figure: Any) -> None:
    """Instead of `canvas.draw` while plots are built: all of it but the pixels."""
    renderer = figure._get_renderer()
    with renderer._draw_disabled():
        figure.draw(renderer)


def _draw(page: _Page) -> None:
    """Draw every plot in its place, and those that place labels once more."""
    page.layout.execute(page.figure)  # empty yet, but this takes off the gutters
    for place in page.places:
        place.paint()
    _arrange(page)
    labelled = waiting = [place for place in page.places if place.asks]
    for _ in range(3):
        for place in waiting:
            place.settle()
            place.paint()
        _share(page)
        if not any(place.lacks() for place in waiting):
            break
        # what was drawn after the labels takes room too: that moves some frames
        _arrange(page)
        waiting = [place for place in labelled if place.moved()]


def _arrange(page: _Page) -> None:
    """Give every frame its final size and place."""
    _share(page)
    if short := page.lay_out():
        # where one plot does not fit matplotlib lays out none, so others may be
        # named too
        names = []
        for place in short:
            name = place.letter or str(page.places.index(place) + 1)
            title = place.plot.texts[0]
            names.append(f"{name} ({title})" if title else name)
        width, height = page.figure.get_size_inches()
        raise ValueError(
            f"No room for one of the plots {', '.join(names)} in a figure of "
            f"{width:.4g} x {height:.4g} inches. Make it larger with "
            "`.size(width=..., height=...)`, "
            "or give the plot a larger share with `widths`, `heights` or `design`"
        )
    _line_up(page.places)
    _level_maps(page.places, page.uneven)


def _axes_of(drawn: Any) -> Iterator[Axes]:
    """Every axes in what a plot or panel drew, but none of a heatmap."""
    if isinstance(drawn, Axes):
        yield drawn
    elif isinstance(drawn, list | np.ndarray):
        for part in drawn:
            yield from _axes_of(part)


def _folded(
    target: Any,
    handles: list[Any],
    names: list[str],
    room: float,
    **look: Any,
) -> Legend:
    """A legend of at most `ncols` columns, as many as `room` pixels hold.

    Names wider than that alone are wrapped.
    """
    for columns in range(look.pop("ncols"), 0, -1):
        legend = target.legend(handles, names, ncols=columns, **look)
        wide = legend.get_window_extent().width
        if wide <= room:
            return legend
        legend.remove()
    letters = int(max(map(len, names)) * room / wide)
    while True:  # letters are not equally wide, and the handle takes room too
        legend = target.legend(handles, [fill(n, letters) for n in names], **look)
        if legend.get_window_extent().width <= room or letters <= 8:
            return legend
        legend.remove()
        letters -= 2


def _move_legends(drawn: Any, options: dict[str, Any]) -> None:
    """Draw the first legend of each owner again, as matplotlib's options say."""
    axes = list(_axes_of(drawn))
    found = []
    for owner in dict.fromkeys([*axes, *(ax.figure for ax in axes)]):
        legends = [k for k in owner.get_children() if type(k) is Legend]
        if legends := [k for k in legends if k.get_gid() != "key"]:
            found.append((owner, legends[0]))
            for key in legends[1:]:  # a key to sizes stays, after a second call too
                key.set_gid("key")
    if not found:
        raise ValueError("This plot has no matplotlib legend to move")
    loc = str(options.get("loc", ""))
    outside = loc.startswith("outside")
    flat = loc.startswith(("outside lower", "outside upper"))  # beside each other
    same = "handlelength handleheight handletextpad labelspacing columnspacing"
    for owner, old in found:
        target = owner.figure if outside and isinstance(owner, Axes) else owner
        entries = [
            (handle, text.get_text())
            for handle, text in zip(old.legend_handles, old.get_texts(), strict=True)
            # rows have no gaps between lineages
            if handle is not None and (text.get_text() or not flat)
        ]
        # a stack is keyed from the top down, but rows are read first to last
        if flat and old.get_gid() == "stacked" and "reverse" not in options:
            entries.reverse()
        handles, names = [h for h, _ in entries], [n for _, n in entries]
        look: dict[str, Any] = {name: getattr(old, name) for name in same.split()} | {
            "title": old.get_title().get_text() or None,
            "title_fontsize": old.get_title().get_fontsize(),
            "alignment": old.get_alignment(),
            "fontsize": old.get_texts()[0].get_fontsize(),
            "ncols": len(names) if flat else getattr(old, "_ncols", 1),  # no getter
            "frameon": False,
        }
        if flat:
            look |= _ROWS
        look |= options
        # matplotlib would write the legend over a label of all axes: it becomes
        # the heading of the legend
        label = getattr(target, "_supxlabel", None)
        if loc.startswith("outside lower") and label and label.get_text():
            said = [label.get_text(), look["title"]]
            look["title"] = "\n".join(filter(None, said))
            look["title_fontsize"] = label.get_fontsize()
            label.set_text("")
        old.remove()
        kept = target.get_legend() if isinstance(target, Axes) else None
        # of the plot: `.figure` of a subfigure is the whole page
        plot = owner.figure if isinstance(owner, Axes) else owner
        room = plot.bbox.width - 0.02 * plot.figure.dpi
        legend = _folded(target, handles, names, room, **look)
        legend.set_gid("own")  # panels leave it
        if kept:  # `legend` drops the one the axes had
            target.add_artist(kept).set_clip_on(False)


def _is_board(drawn: Any) -> bool:
    """Whether Marsilea drew it: a heatmap of many axes that touch."""
    return hasattr(drawn, "get_main_ax")


def _pixels(ax: Axes) -> Bbox:
    """The frame, or all the room it has if its shape is fixed."""
    return ax.get_position(original=True).transformed(ax.figure.transSubfigure)


def _put(ax: Axes, box: Bbox) -> None:
    ax.set_position(box)
    ax.set_in_layout(True)  # which `set_position` turns off


def _line_up(places: list[_Place]) -> None:
    """Line up the frames of plots whose places share an edge, as patchwork does.

    Frames only ever shrink, so that labels and legends stay on the page.
    """
    old = {p: f for p in places if len(f := p.frames())}
    box = {p: np.r_[f[:, :2].min(axis=0), f[:, 2:].max(axis=0)] for p, f in old.items()}
    new = {p: b.copy() for p, b in box.items()}
    for side, inner in enumerate((max, max, min, min)):  # left, bottom, right, top
        edges: dict[int, list[_Place]] = {}
        for place in box:
            # names placed among points need all the width there is
            if not (side == 2 and place.asks):
                edge = round(place.figure.bbox.extents[side])
                edges.setdefault(edge, []).append(place)
        for group in edges.values():
            # beside tiles are bars and a key, too much to take off others
            firm = [p for p in group if side != 2 or not _is_board(p.drawn)]
            for place in group:
                new[place][side] = inner(box[p][side] for p in [place, *firm])
    for place, was in box.items():
        for axis in (0, 1):
            low, high = new[place][[axis, axis + 2]]
            # rather out of line than next to nothing left; the headers of a heatmap
            # were folded for the width it had
            least = 0.9 if axis == 0 and _is_board(place.drawn) else 0.25
            if high - low > least * (was[axis + 2] - was[axis]):
                _squeeze(place, axis, old[place][:, [axis, axis + 2]], low, high)


def _squeeze(
    place: _Place, axis: int, spans: np.ndarray, low: float, high: float
) -> None:
    """Move all that is in a place so that its frames end at `low` and `high`.

    Frames get smaller, the gaps between them do not, and what is outside of them
    moves along.
    """
    # the spans of the frames, those that overlap as one
    edges: list[float] = []
    for start, stop in sorted(spans.tolist()):
        if edges and start <= edges[-1] + 0.5:
            edges[-1] = max(edges[-1], stop)
        else:
            edges += [start, stop]
    if np.allclose([edges[0], edges[-1]], [low, high], atol=0.5):
        return
    sizes = np.diff(edges)
    gaps = sizes[1::2].sum()
    sizes[::2] *= (high - low - gaps) / (edges[-1] - edges[0] - gaps)
    moved = low + np.r_[0, np.cumsum(sizes)]
    far = 1e6
    edges, moved = (
        [edges[0] - far, *edges, edges[-1] + far],
        [low - far, *moved, high + far],
    )

    figure = place.figure
    inside = figure.transSubfigure.inverted()
    boxes = [_pixels(ax).get_points() for ax in figure.axes]  # all, then move any
    for ax, points in zip(figure.axes, boxes, strict=True):
        points[:, axis] = np.interp(points[:, axis], edges, moved)
        _put(ax, Bbox(inside.transform(points)))
    label = getattr(figure, "_supylabel" if axis == 0 else "_supxlabel", None)
    if label is not None:
        at = figure.transSubfigure.transform(label.get_position())
        at[axis] = np.interp(at[axis], edges, moved)
        label.set_position(inside.transform(at))


def _share(page: _Page) -> None:
    """One scale for the plots of a row or column that share it, labelled once."""
    for which, group in page.sharing():
        scales = [_scale(ax, which) for ax in group]
        if any(scale != scales[0] for scale in scales):
            raise ValueError(
                f"Cannot share {which}: the plots differ in scale or in names, {scales}"
            )
        limits = [getattr(ax, f"get_{which}lim")() for ax in group]
        low, high = np.min(limits), np.max(limits)
        # the one that keeps its labels is the leftmost, or the lowest
        kept = getattr(group[-1 if which == "x" else 0], f"get_{which}label")()
        for ax in group[:-1] if which == "x" else group[1:]:
            side = "labelbottom" if which == "x" else "labelleft"
            getattr(ax, f"{which}axis").set_tick_params(**{side: False})
            # a title that says something else, such as another gene, stays
            if getattr(ax, f"get_{which}label")() == kept:
                getattr(ax, f"set_{which}label")("")
        for ax in group:
            flipped = scales[0][1]
            getattr(ax, f"set_{which}lim")((high, low) if flipped else (low, high))


def _link(which: str, group: list[Axes]) -> None:
    """Make later changes to one of the shared axes count for all."""
    keep = group[-1 if which == "x" else 0]
    joined = getattr(keep, f"get_shared_{which}_axes")().joined
    for ax in group:
        if ax is not keep and not joined(ax, keep):
            getattr(ax, f"share{which}")(keep)


def _scale(ax: Axes, which: str) -> tuple[str, bool, list[str] | None]:
    """What two axes must agree on: the scale, its direction and any names."""
    axis = getattr(ax, f"{which}axis")
    names = None
    if isinstance(axis.get_major_formatter(), FixedFormatter | StrCategoryFormatter):
        names = [re.sub(_COUNT, "", t.get_text()) for t in axis.get_ticklabels()]
    return axis.get_scale(), bool(axis.get_inverted()), names


def _colour_key(ax: Axes) -> Legend | None:
    """The legend, unless it explains more than colours, such as sizes: it stays."""
    legend = ax.get_legend()
    if legend is not None and legend.get_gid() == "own":
        return None
    titled = legend is not None and legend.get_title().get_text()
    if titled and not all(isinstance(key, Patch) for key in legend.legend_handles):
        return None
    return legend


def _entries(legend: Legend) -> list[tuple[str, Any]]:
    """Name and handle of a legend, without the gaps between lineages."""
    found = zip(legend.get_texts(), legend.legend_handles, strict=True)
    return [(text.get_text(), handle) for text, handle in found if text.get_text()]


def _keys(drawn: Any) -> dict[str, Any]:
    """Name to legend handle over all axes of a plot."""
    keys: dict[str, Any] = {}
    for ax in _axes_of(drawn):
        if legend := _colour_key(ax):
            entries = _entries(legend)
            full = [name for name, _ in entries]
            bare = [re.sub(_COUNT, "", name) for name in full]
            # "T (1)" and "T (2)" are two names, not one with two counts
            names = bare if len(set(bare)) == len(bare) else full
            keys |= dict(zip(names, (handle for _, handle in entries), strict=True))
    return keys


def _colour(handle: Any) -> str:
    # patches and dots have a face, lines only a colour
    face = "get_facecolor" if hasattr(handle, "get_facecolor") else "get_color"
    shade = getattr(handle, face)()  # a hollow dot has none, but an edge
    return to_hex(to_rgba_array(shade if len(shade) else handle.get_edgecolor())[0])


def _taken(drawn: Any) -> tuple[float, float, float, bool]:
    """Of the legends at the right of a plot, in inches.

    The width that goes if its colours are said elsewhere, the height of all of
    them, the width of the widest and whether `.legend()` can move one of them.
    """
    found, movable = [(0.0, 0.0, 0.0)], False
    for ax in _axes_of(drawn):
        edge = ax.get_window_extent().x1 - 1  # not one inside the frame or above it
        boxes = {
            legend: box
            for legend in ax.get_children()
            if isinstance(legend, Legend) and legend.get_gid() != "own"
            if (box := legend.get_window_extent()).x0 >= edge
        }
        if not boxes:
            continue
        colours = _colour_key(ax)
        stays = max((b.width for k, b in boxes.items() if k is not colours), default=0)
        goes = max(boxes[colours].width - stays, 0) if colours in boxes else 0
        widest = max(b.width for b in boxes.values())
        key = ax.get_legend()  # not one that a move left behind, or it moves for ever
        movable = movable or (key in boxes and key.get_gid() != "key")
        high = sum(b.height for b in boxes.values())
        dpi = ax.figure.dpi
        found.append((goes / dpi, high / dpi, widest / dpi))
    wide, high, widest = np.max(found, axis=0)
    return float(wide), float(high), float(widest), movable


def _shared(figure: Any, keys: dict[str, Any], where: str, length: float) -> Legend:
    """The legend of a panel, along `length` inches of its plots."""
    handles, names = list(keys.values()), list(keys)
    look: dict[str, Any] = {"handlelength": 0.9, "handleheight": 0.9} | _ROWS
    dpi = figure.figure.dpi
    if where == "bottom":
        look |= {"loc": "center", "ncols": len(names)}
        return _folded(figure, handles, names, length * dpi, **look)
    legend = figure.legend(handles, names, loc="center left", **look)
    columns = int(np.ceil(legend.get_window_extent().height / dpi / length))
    if columns > 1:
        legend.remove()
        look["ncols"] = columns
        legend = figure.legend(handles, names, loc="center left", **look)
    return legend


def _strip(keys: dict[str, Any], where: str, length: float) -> float:
    """Inches that the legend of a panel takes, at the right or at the bottom."""
    figure = _blank(1, 1)
    box = _shared(figure, keys, where, length).get_window_extent()
    return (box.width if where == "right" else box.height) / figure.dpi + 0.1


def _beside(figure: Any, keys: dict[str, Any], where: str) -> SubFigure:
    """Write the legend at one side, and give the part that is left for the plots."""
    width, height = figure.bbox.size / figure.dpi
    length = height if where == "right" else width
    thick = _strip(keys, where, length)
    if where == "right":
        plots, strip = figure.subfigures(
            1, 2, wspace=0, width_ratios=[width - thick, thick]
        )
    else:
        plots, strip = figure.subfigures(
            2, 1, hspace=0, height_ratios=[height - thick, thick]
        )
    _shared(strip, keys, where, length)
    return plots


def _own(draw: Callable[[Axes], object]) -> Plot:
    """A plot of your own, from a function that draws on the axes it gets."""

    def recipe() -> Axes:
        ax = _new_axes(3.5, 2.5)
        draw(ax)
        return ax

    return Plot(recipe)


def _heading(
    figure: Any,
    head: float,
    letter: str | None,
    title: str | None,
    subtitle: str | None,
) -> Figure | SubFigure:
    """Write the heading, and give the part of the figure under it."""
    if not head:
        return figure
    height = figure.bbox.height / figure.dpi
    parts = figure.subfigures(2, 1, hspace=0, height_ratios=[head, height - head])
    strip, below = cast("Sequence[SubFigure]", parts)

    def write(text: str, right: float, down: float, **style: Any) -> None:
        points = ScaledTranslation(right / 72, -down / 72, strip.dpi_scale_trans)
        strip.text(0, 1, text, transform=strip.transSubfigure + points, **style)

    bold: dict[str, Any] = {"fontweight": "bold", "color": INK}
    if letter:
        write(letter, 3, 10, fontsize=8, **bold)
    left = 15 if letter else 3
    # matplotlib puts a text of several lines on the baseline of its last one
    last = 10 + 9 * (title or "").count("\n")
    if title:
        write(title, left, last, fontsize=7.5, **bold)
    if subtitle:
        under = last + 9 + 7.2 * subtitle.count("\n")
        write(subtitle, left, under, fontsize=6, color=GREY)
    return below


def atomic(draw: Callable[P, Any]) -> Callable[P, Plot]:
    """Make a drawing function give a `Plot` instead of drawing at once."""
    known = signature(draw)

    @wraps(draw)
    def make(*args: P.args, **kwargs: P.kwargs) -> Plot:
        call = known.bind(*args, **kwargs)
        ax = call.arguments.pop("ax", None)
        plot = Plot(lambda: draw(*call.args, **call.kwargs))
        if ax is not None:  # the caller's own figure: draw there, now
            with plt.style.context(_STYLE):
                drawn = draw(*args, **kwargs)
            plot.__dict__["_drawn"] = (ax.get_figure(root=True), drawn)
        return plot

    return make


@beartype
def panel(
    *plots: "Part",
    ncol: int | None = None,
    design: str | None = None,
    widths: Sequence[float | int] | None = None,
    heights: Sequence[float | int] | None = None,
    letters: Literal["a", "A"] | None = "a",
    legend: Literal["right", "bottom"] | None = None,
    share: Literal["x", "y"] | None = None,
) -> Panel:
    """Put plots, or other panels, together in one figure.

    Frames of plots in one column or row line up. The places are equally large
    unless `widths`, `heights` or `design` say otherwise, and the figure is as
    large as its largest plot needs in every place. A plot of a fixed shape, such
    as a map, gets no wider or taller place than it can fill or has alone;
    `widths` and `heights` are taken as they are. Maps are drawn at one size,
    whatever their legends take, and the figure grows for a legend. `.size` on a
    plot inside says what that plot needs; the panel sets the places. Text keeps
    its size in points, so a figure can be too small for its plots: the error then
    names them.

    `a | b` and `a + b` are `panel(a, b)`, `a / b` has `ncol=1`, and a chain such
    as `a | b | c` is one row.

    Args:
        *plots: In reading order. A function is a plot too: it gets an axes and
            draws on it, with matplotlib or seaborn.
        ncol: Plots per row. Defaults to all of them in one row.
        design: The layout as text instead, a letter per plot and a dot for an
            empty place: `"AAB\\nCCC"` gives the first plot two of three columns
            and the third a row of its own.
        widths: Relative width of each column.
        heights: Relative height of each row.
        letters: `"a"` or `"A"` to letter the plots, `None` for no letters. The
            outermost panel letters the plots of all panels in it.
        legend: One legend for all plots, `"right"` of them or at the `"bottom"`.
            Names that repeat show once, without counts. Dot sizes and colour
            bars stay with their plot. Left out, a legend that another plot says
            too is still written once, and in a panel made narrower than it wants,
            a single legend that would leave a map less than half its place goes
            to the bottom.
        share: `"y"` for one y scale per row, `"x"` for one x scale per column.
            The numbers or names are written once, and so is an axis title that
            is the same. Plots of panels in it count too; maps, which have no
            axes to see, do not.

    Returns:
        The panel, which is a plot too.

    Raises:
        ValueError: If `design` does not fit the plots, or `widths` or `heights`
            has the wrong length. On drawing: if a plot has no room, one name has
            two colours in a shared legend, or shared axes differ in scale or names.

    Examples:
        >>> umap = bp.pl.embedding_plot(
        ...     sc,
        ...     embedding="umap",
        ...     colour_by="cell_type",
        ... )
        >>> dots = bp.pl.dot_plot(
        ...     sc,
        ...     features=genes,
        ...     groupby="cell_type",
        ... )
        >>> umap | dots
        >>> bp.panel(
        ...     umap, composition, legend="bottom"
        ... ).size(width="page")
        >>> umap | (
        ...     lambda ax: seaborn.histplot(
        ...         obs, x="nnz", ax=ax
        ...     )
        ... )
        >>> bp.panel(
        ...     umap,
        ...     dots,
        ...     widths=[1, 2],
        ...     letters="A",
        ... ).save(path="figure_1.pdf")
    """
    if not plots:
        raise ValueError("A panel needs at least one plot")
    if ncol is not None and ncol < 1:
        raise ValueError("`ncol` must be above 0")
    if design is None:
        across = ncol or len(plots)
        spots = [
            (slice(i // across, i // across + 1), slice(i % across, i % across + 1))
            for i in range(len(plots))
        ]
        shape = (spots[-1][0].stop, min(across, len(plots)))
    else:
        spots, shape = _places(design, len(plots))
    for name, given, count in (
        ("widths", widths, shape[1]),
        ("heights", heights, shape[0]),
    ):
        if given is not None and (len(given) != count or min(given) <= 0):
            raise ValueError(f"`{name}` needs {count} numbers above 0")
    return Panel(
        recipe=lambda: None,
        plots=tuple(p if isinstance(p, Plot) else _own(p) for p in plots),
        spots=tuple(spots),
        shape=shape,
        widths=None if widths is None else tuple(map(float, widths)),
        heights=None if heights is None else tuple(map(float, heights)),
        letters=letters,
        gathered=legend,
        share=share,
    )


def _places(
    design: str, count: int
) -> tuple[list[tuple[slice, slice]], tuple[int, int]]:
    """The rows and columns of every letter, and how many there are of each."""
    axes = Figure().subplot_mosaic(design)
    if len(axes) != count:
        raise ValueError(f"`design` has {len(axes)} letters for {count} plots")
    specs = [spec for name in sorted(axes) if (spec := axes[name].get_subplotspec())]
    spots = [
        (
            slice(spec.rowspan.start, spec.rowspan.stop),
            slice(spec.colspan.start, spec.colspan.stop),
        )
        for spec in specs
    ]
    return spots, specs[0].get_gridspec().get_geometry()


def _join(first: "Part", second: "Part", how: Literal["|", "/"]) -> Panel:
    parts: list[Part] = []
    for part in (first, second):
        # a chain made the same way, and not changed since, goes on
        if (
            isinstance(part, Panel)
            and part.joined == how
            and (part.texts, part.edits, part.inches) == ((None, None), (), None)
        ):
            parts += part.plots
        else:
            parts.append(part)
    made = panel(*parts, ncol=None if how == "|" else 1)
    return replace(made, joined=how)


# what goes into a panel: a plot, or a function that draws on an axes
Part = Plot | Callable[[Axes], object]
