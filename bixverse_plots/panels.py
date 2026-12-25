"""Atomic plots, and panels put together from them.

A `Plot` is a recipe, as in ggplot2: it is drawn when it is shown, saved or
opened with `.ax`. That is why a panel can draw the same plot again at another
size.

A panel is made in this order:

1. Every plot says what size it wants, which gives the rows, the columns and the
   size of the figure (`_natural`).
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
from contextlib import nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property, partial, wraps
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, ParamSpec, cast
from unittest.mock import patch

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
# how oxipng may write a row: the others of its default never win on a plot
_FILTERS = [oxipng.RowFilter.NoOp, oxipng.RowFilter.Bigrams]
_canvas: ContextVar[Canvas] = ContextVar("canvas")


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


def _pdf_images() -> Any:
    """While it is open, matplotlib packs the images of a PDF with `_pack` too.

    There is no setting for it. Should matplotlib change this method, a PDF is only
    larger again.
    """
    from matplotlib.backends.backend_pdf import PdfFile

    write = getattr(PdfFile, "_writePng", None)

    def packed(pdf: PdfFile, *images: Any) -> Any:
        try:
            (image,) = images
            image.save(png := io.BytesIO(), "png", compress_level=0)
            # the PDF says itself what kind of pixels these are
            kinds = ("bit_depth", "color_type", "palette", "grayscale")
            data = _pack(png.getvalue(), **{f"{k}_reduction": False for k in kinds})
            images = (SimpleNamespace(save=lambda file, **_: file.write(data)),)
        except (AttributeError, TypeError, ValueError):
            pass  # what matplotlib gave is written as it is
        return cast(Any, write)(pdf, *images)

    return patch.object(PdfFile, "_writePng", packed, create=True)


@dataclass(frozen=True, eq=False, repr=False)
class Plot:
    """One plot. Show it, save it, or put it in a panel.

    `a | b` puts two plots side by side and `a / b` one above the other;
    `panel` has more options. In a notebook a plot shows itself.
    """

    recipe: Callable[[], Any]
    texts: tuple[str | None, str | None] = (None, None)
    edits: tuple[Callable[[Any], object], ...] = ()
    inches: tuple[float, float | None] | None = None

    @beartype
    def title(self, title: str, subtitle: str | None = None) -> "Plot":
        """The plot with a bold title, and a grey line under it."""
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
            height: Inches. Left out, the plot keeps the height it would have.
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
            >>> plot.edit(change=lambda ax: ax.set_xlabel("log2 FC, stim over ctrl"))
        """
        return replace(self, edits=(*self.edits, change))

    @beartype
    def each(self, change: Callable[[Axes], object]) -> "Plot":
        """The same change to every axes, of every plot in a panel.

        Heatmaps drawn by Marsilea are left alone.

        Examples:
            >>> (volcano_1 | volcano_2).each(change=lambda ax: ax.set_xlim(-8, 8))
        """
        return self.edit(lambda drawn: [change(ax) for ax in _axes_of(drawn)])

    @beartype
    def legend(self, loc: str | tuple[float, float], **kwargs: Any) -> "Plot":
        """The plot with its legend placed by the options of matplotlib's `legend`.

        Colour bars and the keys of a heatmap stay where they are. A legend placed
        here stays with its plot in `bp.panel(legend=...)`, which places the
        shared one.

        Args:
            loc: As in matplotlib. One that starts with `"outside"`, such as
                `"outside lower center"`, puts the legend beside the whole plot.
            **kwargs: Such as `ncols` and `bbox_to_anchor`.

        Examples:
            >>> plot.legend(loc="outside lower center", ncols=4)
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

        A PNG is packed by oxipng, about 30% smaller with the same pixels. JPEG XL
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
            >>> plot.save(path="figure.pdf", width=10, height=8)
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
        packing = _pdf_images() if kind == "pdf" else nullcontext()
        with plt.style.context(_STYLE), packing:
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
        return panel(self, other)

    def __ror__(self, other: "Part") -> "Panel":
        return panel(other, self)

    def __truediv__(self, other: "Part") -> "Panel":
        return panel(self, other, ncol=1)

    def __rtruediv__(self, other: "Part") -> "Panel":
        return panel(other, self, ncol=1)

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
            width, height = self._sized(width, height)
            pages.append(_blank(width, height + head))
            pages[0].set_layout_engine(_Steady())
            pages[0].canvas.draw = partial(_measure, pages[0])
            return _heading(pages[0], head, None, *self.texts)

        with plt.style.context(_STYLE):
            drawn = self._run(page)
            for change in self.edits:
                change(drawn)
        del pages[0].canvas.draw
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
    def _bare(self) -> tuple[tuple[float, float], dict[str, Any]]:
        """The size without the legend at the right, and what the legend says."""
        place = _Place(self, _blank(1, 1))
        place.paint()
        width, height = place.figure.bbox.size / place.figure.dpi
        return (width - _taken(place.drawn), height), _keys(place.drawn)

    def _head(self, lettered: bool) -> float:
        """Inches above the plot for its letter, title and grey line."""
        title, subtitle = self.texts
        return (23 if subtitle else 14 if title or lettered else 0) / 72

    def _top(self, lettered: bool) -> float:
        """The heading that is in line with those of the plots beside it."""
        return self._head(lettered)

    def _natural(self, bare: bool, lettered: bool, top: float) -> tuple[float, float]:
        """The size without the heading; `bare` is without the legend."""
        return self._bare[0] if bare else self._sized(*self._wants)

    def _place(
        self, page: "_Page", part: Any, head: float, bare: bool, top: float
    ) -> "_Place | list":
        """Take a place on the page; it is drawn once every plot has one."""
        letter = next(page.letters, None)
        figure = _heading(part, head, letter, *self.texts)
        page.places.append(_Place(self, figure, bare, letter))
        return page.places[-1]


@dataclass(frozen=True, eq=False, repr=False)
class Panel(Plot):
    """Several plots in one figure. Made with `panel`, `a | b` or `a / b`."""

    plots: tuple[Plot, ...] = ()
    spots: tuple[tuple[slice, slice], ...] = ()  # rows and columns of each plot
    widths: tuple[float, ...] | None = None
    heights: tuple[float, ...] | None = None
    letters: Literal["a", "A"] | None = "a"
    gathered: Literal["right", "bottom"] | None = None
    share: Literal["x", "y"] | None = None

    @beartype
    def each(self, change: Callable[[Axes], object]) -> Plot:
        """The same change to every axes, of every plot in the panel.

        Heatmaps drawn by Marsilea are left alone.

        Examples:
            >>> (volcano_1 | volcano_2).each(change=lambda ax: ax.set_xlim(-8, 8))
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
            width, height = self._natural(False, bool(letters), 0)
            page = _Page(_blank(width, height + head), iter(letters), bool(letters))
            tree = self._place(page, page.figure, head, False, 0)
            _draw(page)
            drawn = self._gather(tree)
            if page.edited:
                _arrange(page)
            for which, group in page.sharing():
                _link(which, group)
        return page.figure, drawn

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
                new = plot._bare[1]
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
        numbered = {re.sub(_NUMBER, "", n) for n in keys if re.match(_NUMBER, n)}
        return {n: handle for n, handle in keys.items() if n not in numbered}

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
        self, bare: bool, lettered: bool, top: float
    ) -> tuple[list[tuple[float, float]], list[float], list[float]]:
        """The headings, rows and columns, in inches.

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
        high, wide = [], []
        for plot, spot, (head, inner) in zip(
            self.plots, self.spots, heads, strict=True
        ):
            width, height = plot._natural(bare, lettered, inner)
            high.append((spot[0], height + head))
            wide.append((spot[1], width))
        return heads, _tracks(high), _tracks(wide)

    def _natural(self, bare: bool, lettered: bool, top: float) -> tuple[float, float]:
        keys = self._legend if self.gathered else {}
        _, rows, columns = self._grid(bare or bool(keys), lettered, top)
        width, height = sum(columns), sum(rows)
        if keys and self.gathered == "right":
            width += _strip(keys, "right", height)[1]
        elif keys:
            height += _strip(keys, "bottom", width)[1]
        return self._sized(width, height)

    def _place(
        self, page: "_Page", part: Any, head: float, bare: bool, top: float
    ) -> "_Place | list":
        page.edited |= bool(self.edits)
        figure = _heading(part, head, None, *self.texts)
        if self.gathered and self._legend:
            figure = _beside(figure, self._legend, self.gathered)
            bare = True
        heads, rows, columns = self._grid(bare, page.lettered, top)
        grid = figure.add_gridspec(
            len(rows),
            len(columns),
            width_ratios=self.widths or columns,
            height_ratios=self.heights or rows,
            # matplotlib takes a share of the page, over the rows or columns
            wspace=_GUTTER * len(columns) / page.figure.get_figwidth(),
            hspace=_GUTTER * len(rows) / page.figure.get_figheight(),
        )
        first = len(page.places)
        tree = [
            plot._place(page, figure.add_subfigure(grid[spot]), head, bare, inner)
            for plot, spot, (head, inner) in zip(
                self.plots, self.spots, heads, strict=True
            )
        ]
        if self.share:
            page.share(self.share, page.places[first:])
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
                ax
                for ax in _axes_of(self.drawn)
                if ax.axison and ax.get_aspect() == "auto" and not ax.get_box_aspect()
            ]
        return np.array([_pixels(ax).extents for ax in axes]).reshape(-1, 4)

    def lacks(self) -> tuple[bool, bool]:
        """Whether the plot needs more width, and whether it needs more height."""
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
            )
            over = np.maximum(place.p0 - drawn.p0, drawn.p1 - place.p1)
            short = (frames.min(axis=0) < _LEAST * dpi) | (over > 0.02 * dpi)
        return bool(short[0]), bool(short[1])


@dataclass(eq=False)
class _Page:
    """The figure of a panel, with a place for each of its plots."""

    figure: Figure
    letters: Iterator[str]
    lettered: bool
    places: list[_Place] = field(default_factory=list)
    shared: list[tuple[str, list[_Place]]] = field(default_factory=list)
    edited: bool = False  # by an edit of a panel, not of a plot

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
                short = [place for place in short if any(place.lacks())]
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
        """The axes that share one, of the plots that have a single axes."""
        for which, places in self.shared:
            drawn = [list(_axes_of(place.drawn)) for place in places]
            if len(group := [axes[0] for axes in drawn if len(axes) == 1]) > 1:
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
        if not any(any(place.lacks()) for place in waiting):
            break
        # what was drawn after the labels takes room too: that moves some frames
        _arrange(page)
        waiting = [place for place in labelled if place.moved()]


def _arrange(page: _Page) -> None:
    """Give every frame its final size and place."""
    _share(page)
    if short := page.lay_out():
        raise ValueError(_advice(page, short))
    _line_up(page.places)


def _advice(page: _Page, short: list[_Place]) -> str:
    """Name the plots that do not fit, and a size of the figure that holds them."""
    names, grow = [], np.ones(2)
    for place in short:
        has = np.maximum(place.figure.bbox.size / page.figure.dpi, 0.1)
        needs = has
        # on its own: where one plot does not fit, matplotlib lays out none
        while any(lacks := _alone(place, needs)) and max(needs) < 50:
            needs = needs * np.where(lacks, 1.1, 1)
        # once it is wide enough, the height it had may be enough
        if not any(_alone(place, flat := np.array([needs[0], has[1]]))):
            needs = flat
        if any(needs > has):
            title = place.plot.texts[0]
            name = place.letter or str(page.places.index(place) + 1)
            names.append(f"{name} ({title})" if title else name)
            grow = np.maximum(grow, needs / has)
    size = page.figure.get_size_inches()
    wide, high = np.where(grow > 1, np.ceil(size * grow * 10) / 10, size)
    return (
        f"No room for plot {', '.join(names)} in a figure of {size[0]:.4g} x "
        f"{size[1]:.4g} inches. It fits with `.size({wide:.4g}, {high:.4g})`; or give "
        "it a larger share with `widths`, `heights` or `design`"
    )


def _alone(place: _Place, size: np.ndarray) -> tuple[bool, bool]:
    """Whether a plot lacks width or height on a page of this size."""
    page = _Page(_blank(1, 1), iter(""), False)
    page.places.append(_Place(place.plot.size(*size.tolist()), page.figure, place.bare))
    page.places[0].paint()
    page.lay_out()
    return page.places[0].lacks()


def _tracks(needs: list[tuple[slice, float]]) -> list[float]:
    """The size of every row or column, so that each plot gets what it needs."""
    sizes = np.zeros(max(span.stop for span, _ in needs))
    for span, need in sorted(needs, key=lambda n: n[0].stop - n[0].start):
        short = need - sizes[span].sum()
        sizes[span] += max(short, 0) / (span.stop - span.start)
    # a row or column of dots only is a blank place, as wide as the others are
    sizes[sizes == 0] = sizes[sizes > 0].mean()
    return sizes.tolist()


def _axes_of(drawn: Any) -> Iterator[Axes]:
    """Every axes in what a plot or panel drew, but none of a heatmap."""
    if isinstance(drawn, Axes):
        yield drawn
    elif isinstance(drawn, list | np.ndarray):
        for part in drawn:
            yield from _axes_of(part)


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
    outside = str(options.get("loc", "")).startswith("outside")
    same = "handlelength handleheight handletextpad labelspacing columnspacing"
    for owner, old in found:
        target = owner.figure if outside and isinstance(owner, Axes) else owner
        names = [text.get_text() for text in old.get_texts()]
        look: dict[str, Any] = {name: getattr(old, name) for name in same.split()} | {
            "title": old.get_title().get_text() or None,
            "title_fontsize": old.get_title().get_fontsize(),
            "alignment": old.get_alignment(),
            "fontsize": old.get_texts()[0].get_fontsize(),
            "ncols": getattr(old, "_ncols", 1),  # matplotlib has no getter
            "frameon": False,
        }
        old.remove()
        kept = target.get_legend() if isinstance(target, Axes) else None
        look |= options
        handles = [h for h in old.legend_handles if h is not None]
        target.legend(handles, names, **look).set_gid("own")  # panels leave it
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
        for ax in group[:-1] if which == "x" else group[1:]:
            side = "labelbottom" if which == "x" else "labelleft"
            getattr(ax, f"{which}axis").set_tick_params(**{side: False})
            getattr(ax, f"set_{which}label")("")
        for ax in group:
            flipped = scales[0][1]
            getattr(ax, f"set_{which}lim")((high, low) if flipped else (low, high))


def _link(which: str, group: list[Axes]) -> None:
    """Make later changes to one of the shared axes count for all."""
    keep = group[-1 if which == "x" else 0]
    for ax in group:
        if ax is not keep:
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


def _keys(drawn: Any) -> dict[str, Any]:
    """Name to legend handle over all axes of a plot."""
    keys: dict[str, Any] = {}
    for ax in _axes_of(drawn):
        if legend := _colour_key(ax):
            full = [text.get_text() for text in legend.get_texts()]
            bare = [re.sub(_COUNT, "", name) for name in full]
            # "T (1)" and "T (2)" are two names, not one with two counts
            names = bare if len(set(bare)) == len(bare) else full
            keys |= dict(zip(names, legend.legend_handles, strict=True))
    return keys


def _colour(handle: Any) -> str:
    # patches and dots have a face, lines only a colour
    face = "get_facecolor" if hasattr(handle, "get_facecolor") else "get_color"
    shade = getattr(handle, face)()  # a hollow dot has none, but an edge
    return to_hex(to_rgba_array(shade if len(shade) else handle.get_edgecolor())[0])


def _taken(drawn: Any) -> float:
    """Inches that a legend to the right of a plot takes."""
    widths = [
        box.width / ax.figure.dpi
        for ax in _axes_of(drawn)
        if (legend := _colour_key(ax))
        # not one inside the frame or above it
        and (box := legend.get_window_extent()).x0 >= ax.get_window_extent().x1 - 1
    ]
    return max(widths, default=0)


def _legend(figure: Figure | SubFigure, keys: dict[str, Any], **kwargs: Any) -> Any:
    handles, names = list(keys.values()), list(keys)
    return figure.legend(handles, names, handlelength=0.9, handleheight=0.9, **kwargs)


def _strip(keys: dict[str, Any], where: str, length: float) -> tuple[int, float]:
    """Columns and thickness in inches of a legend along `length` inches of plots."""

    def extent(columns: int) -> np.ndarray:
        figure = _blank(1, 1)
        legend = _legend(figure, keys, ncols=columns, loc="center")
        return legend.get_window_extent().size / figure.dpi

    if where == "right":
        columns = int(np.ceil(extent(1)[1] / length))
        return columns, extent(columns)[0] + 0.1
    fits = (n for n in range(len(keys), 1, -1) if extent(n)[0] <= length)
    columns = next(fits, 1)
    return columns, extent(columns)[1] + 0.1


def _beside(figure: Any, keys: dict[str, Any], where: str) -> SubFigure:
    """Write the legend at one side, and give the part that is left for the plots."""
    width, height = figure.bbox.size / figure.dpi
    if where == "right":
        columns, thick = _strip(keys, where, height)
        plots, strip = figure.subfigures(
            1, 2, wspace=0, width_ratios=[width - thick, thick]
        )
        _legend(strip, keys, ncols=columns, loc="center left")
    else:
        columns, thick = _strip(keys, where, width)
        plots, strip = figure.subfigures(
            2, 1, hspace=0, height_ratios=[height - thick, thick]
        )
        _legend(strip, keys, ncols=columns, loc="center")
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
    if title:
        write(title, left, 10, fontsize=7.5, **bold)
    if subtitle:
        write(subtitle, left, 19, fontsize=6, color=GREY)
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

    Frames of plots in one column or row line up. Every plot keeps the size it
    has on its own, and the figure is as large as they need. Change that with
    `widths`, `heights` or `.size`. Text keeps its size in points, so a figure can
    be too small for its plots: the error then names a size that fits.

    Args:
        *plots: In reading order. A function is a plot too: it gets an axes and
            draws on it, with matplotlib or seaborn.
        ncol: Plots per row. Defaults to all of them in one row.
        design: The layout as text instead, a letter per plot and a dot for an
            empty place: `"AAB\\nCCC"` gives the first plot two of three columns
            and the third a row of its own.
        widths: Relative width of each column.
        heights: Relative height of each row.
        letters: `"a"` or `"A"` to letter the plots, `None` for no letters.
        legend: One legend for all plots, `"right"` of them or at the `"bottom"`.
            Names that repeat show once, without counts. Dot sizes and colour
            bars stay with their plot.
        share: `"y"` for one y scale per row, `"x"` for one x scale per column,
            labelled once. Plots of panels in it count too.

    Returns:
        The panel, which is a plot too.

    Raises:
        ValueError: If `design` does not fit the plots, or `widths` or `heights`
            has the wrong length. On drawing: if a plot has no room, one name has
            two colours in a shared legend, or shared axes differ in scale or names.

    Examples:
        >>> umap = bp.pl.embedding_plot(sc, embedding="umap", colour_by="cell_type")
        >>> dots = bp.pl.dot_plot(sc, features=genes, groupby="cell_type")
        >>> umap | dots
        >>> bp.panel(umap, composition, legend="bottom").size(width="page")
        >>> umap | (lambda ax: seaborn.histplot(obs, x="nnz", ax=ax))
        >>> bp.panel(umap, dots, widths=[1, 2], letters="A").save(path="figure_1.pdf")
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
    else:
        spots = _places(design, len(plots))
    for name, given, axis in (("widths", widths, 1), ("heights", heights, 0)):
        count = max(spot[axis].stop for spot in spots)
        if given is not None and (len(given) != count or min(given) <= 0):
            raise ValueError(f"`{name}` needs {count} numbers above 0")
    return Panel(
        recipe=lambda: None,
        plots=tuple(p if isinstance(p, Plot) else _own(p) for p in plots),
        spots=tuple(spots),
        widths=None if widths is None else tuple(map(float, widths)),
        heights=None if heights is None else tuple(map(float, heights)),
        letters=letters,
        gathered=legend,
        share=share,
    )


def _places(design: str, count: int) -> list[tuple[slice, slice]]:
    # a dot or, as in patchwork, a # is an empty place
    lines = design.replace(" ", "").replace("#", ".").split()
    if len(set(map(len, lines))) != 1:
        raise ValueError("The lines of `design` must be equally long")
    grid = np.array([list(line) for line in lines])
    names = sorted(set(grid.ravel()) - {"."})
    if len(names) != count:
        raise ValueError(f"`design` has {len(names)} letters for {count} plots")
    spots = []
    for name in names:
        rows, columns = np.nonzero(grid == name)
        spot = (
            slice(int(rows.min()), int(rows.max()) + 1),
            slice(int(columns.min()), int(columns.max()) + 1),
        )
        if not (grid[spot] == name).all():
            raise ValueError(f"{name} is not a rectangle in `design`")
        spots.append(spot)
    return spots


# what goes into a panel: a plot, or a function that draws on an axes
Part = Plot | Callable[[Axes], object]
