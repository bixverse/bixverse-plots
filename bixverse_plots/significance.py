"""Tests between the groups of a distribution plot, and the brackets that show them.

The statistics are those of `scipy.stats`. What is compared is worked out first,
since the plot is made higher for its brackets; they are drawn last, over the
counts, once the final width of a group is known.
"""

import re
import textwrap
from collections.abc import Callable, Sequence
from functools import partial
from itertools import combinations, count
from typing import Any, Literal, NamedTuple

import numpy as np
from beartype import beartype
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.transforms import (
    Affine2D,
    ScaledTranslation,
    blended_transform_factory,
)
from scipy import stats

from bixverse_plots.look import GREY, INK, _width

# the arguments are named, and set, as in ggpubr; the tests as in scanpy and SciPy
Test = Literal["wilcoxon", "t-test", "kruskal", "friedman", "anova"]
Comparisons = Sequence[tuple[str, str] | list[str]]
Adjust = Literal["holm", "bonferroni", "BH", "BY", "none"]
Label = Literal["p.format", "p.signif"]

# by test and whether it is paired
_TESTS: dict[tuple[str, bool], tuple[str, Callable[..., Any]]] = {
    ("wilcoxon", False): ("Wilcoxon rank-sum", stats.mannwhitneyu),
    ("wilcoxon", True): ("Wilcoxon signed-rank", stats.wilcoxon),
    ("t-test", False): ("Welch's t-test", partial(stats.ttest_ind, equal_var=False)),
    ("t-test", True): ("t-test", stats.ttest_rel),
    ("kruskal", False): ("Kruskal-Wallis", stats.kruskal),
    ("friedman", True): ("Friedman", stats.friedmanchisquare),
    ("anova", False): ("One-way ANOVA", stats.f_oneway),
}
# the test of two groups that goes with a global one
_OF_TWO = {"kruskal": "wilcoxon", "friedman": "wilcoxon", "anova": "t-test"}
_CUTS = {0.0001: "****", 0.001: "***", 0.01: "**", 0.05: "*"}
_STARS = "* p ≤ 0.05, ** ≤ 0.01, *** ≤ 0.001, **** ≤ 0.0001"
_MOST = 10  # pairs that are compared unasked
_TIP, _LINE, _GAP = 2.5, 7.5, 2.0  # points: a tip, a line of text, air
_SIZE = 5.5


class _Ask(NamedTuple):
    """The arguments that all distribution plots share."""

    method: Test | None
    comparisons: Comparisons | None
    ref_group: str | None
    paired: bool
    id: str | None
    p_adjust_method: Adjust
    label: Label


class _Mark(NamedTuple):
    """One p-value over the plot."""

    columns: list[int]  # numbers of the columns compared, from left to right
    text: str
    bracket: bool = True


@beartype
def _checked(ask: _Ask, joins: bool) -> None:
    """Refuse arguments that contradict each other. `joins`: the plot joins pairs."""
    if ask.paired and ask.id is None:
        raise ValueError(
            "`paired` needs `sample_key`, the column that says what is a pair"
        )
    if ask.method is None:
        given = {
            "comparisons": ask.comparisons is not None,
            "ref_group": ask.ref_group is not None,
            "paired": ask.paired and not joins,
            "sample_key": ask.id is not None and not (joins and ask.paired),
            "p_adjust_method": ask.p_adjust_method != "holm",
            "label": ask.label != "p.format",
        }
        if extra := [f"`{name}`" for name, there in given.items() if there]:
            raise ValueError(f"{', '.join(extra)}: choose a `method` too")
    if ask.comparisons is not None and ask.ref_group is not None:
        raise ValueError("Pass `comparisons` or `ref_group`, not both")
    if ask.method == "friedman" and not ask.paired:
        raise ValueError(
            "Friedman is paired: add paired=True and `sample_key`, "
            "or use method='kruskal'"
        )
    if ask.method == "kruskal" and ask.paired:
        raise ValueError("Kruskal-Wallis is not paired: use method='friedman'")
    if ask.method == "anova" and ask.paired:
        raise ValueError(
            "SciPy has no paired ANOVA: use method='friedman', or 't-test' for pairs"
        )


@beartype
def _tested(
    ask: _Ask,
    values: np.ndarray,
    column: np.ndarray,
    key: np.ndarray | None,
    levels: list[str],
    parts: list[str],
    split_by: str | None,
    unit: str,
) -> tuple[list[_Mark], str]:
    """The p-values to write, and the line that says how they were made.

    Args:
        ask: What the caller wants, with a test.
        values: The values as drawn, finite.
        column: The number of each value's column: that of its group times the
            number of parts, plus that of its part.
        key: The number of each value's donor, or None where every value counts.
        levels: The groups.
        parts: The parts of a split group, or one empty name.
        split_by: The name of what the parts are.
        unit: What one value is.
    """
    assert ask.method is not None
    whole, two, pairs, against = _comparisons(ask, levels, parts)
    paired = ask.paired
    columns = len(levels) * len(parts)
    if key is None:
        table = None
    else:  # donors by columns, one mean in each
        shape = (int(key.max()) + 1, columns)
        cell = key * columns + column
        with np.errstate(invalid="ignore"):  # 0 / 0: the donor has no value there
            table = (
                np.bincount(cell, values, shape[0] * columns)
                / np.bincount(cell, minlength=shape[0] * columns)
            ).reshape(shape)

    sizes: list[int] = []
    lost = 0

    def run(test: str, sets: list[list[int]]) -> np.ndarray:
        nonlocal lost
        out = []
        for chosen in sets:
            if table is None:
                samples = [values[column == c] for c in chosen]
            else:
                known = ~np.isnan(table[:, chosen])
                if paired:
                    full = known.all(axis=1)
                    lost += int(known.any(axis=1).sum() - full.sum())
                    known &= full[:, None]
                samples = [table[k, c] for c, k in zip(chosen, known.T, strict=True)]
            out.append(_p_value(test, paired, samples))
            if not np.isnan(out[-1]):
                sizes.extend(len(s) for s in samples if len(s))
        return np.array(out)

    over = run(ask.method, whole)
    missing = lost
    each = run(two, pairs)
    p = np.r_[
        _adjusted(over, ask.p_adjust_method), _adjusted(each, ask.p_adjust_method)
    ]
    names = [_TESTS[ask.method, paired][0]] if whole else []
    names += [_TESTS[two, paired][0]] if pairs else []
    if np.isnan(p).all():
        raise ValueError(
            f"{' and '.join(names)} cannot be run: "
            f"{'fewer than two complete pairs' if paired else 'fewer than two values'}"
            " in a group, or all of them the same"
        )
    texts = [_p_text(v, ask.label == "p.signif") for v in p]
    if whole and parts == [""]:  # one global test, which names itself
        texts[0] = f"{names[0]}, {texts[0]}"
    marks = [_Mark(c, t) for c, t in zip([*whole, *pairs], texts, strict=True)]
    if against is not None:  # a p-value over each group, no bracket
        over_each = [_Mark(m.columns[1:], m.text, False) for m in marks[len(whole) :]]
        marks[len(whole) :] = over_each
        marks += [_Mark([c], "ref.", False) for c in sorted({p[0] for p in pairs})]

    note = names[0]
    if whole and pairs:
        note += f" over all, {names[1]} per pair"
    if against:
        note += f", each against {against}"
    if split_by and pairs and pairs[0][0] // len(parts) != pairs[0][1] // len(parts):
        note += f" within each {split_by}"
    n = f"n = {min(sizes)}" + (f" to {max(sizes)}" if min(sizes) < max(sizes) else "")
    out = [
        f"{left} incomplete {kind}{'s' if left > 1 else ''}"
        for left, kind in ((missing, "set"), (lost - missing, "pair"))
        if left
    ]
    n += f", {' and '.join(out)} left out" if out else ""
    if paired:
        note += f", paired by {ask.id} ({n})"
    elif ask.id:
        note += f", one mean per {ask.id} ({n} per group)"
    else:
        note += f", every {unit} counted as independent"
    if (most := max(len(over), len(each))) > 1:
        how = ask.p_adjust_method
        name = how if how.isupper() else how.capitalize()
        note += (
            f", not adjusted for {most} tests"
            if how == "none"
            else f", {name} adjusted"
        )
    if np.isnan(p).any():
        note += ". n/a: fewer than 2 values, or all the same"
    return marks, note + (f"\n{_STARS}" if ask.label == "p.signif" else "")


def _comparisons(
    ask: _Ask, levels: list[str], parts: list[str]
) -> tuple[list[list[int]], str, list[list[int]], str | None]:
    """The columns of every global test, the test of two, its pairs, the reference."""
    assert ask.method is not None
    split = parts != [""]
    in_groups = [
        [i * len(parts) + j for j in range(len(parts))] for i in range(len(levels))
    ]
    in_parts = [list(c) for c in zip(*in_groups, strict=True)]
    compare, ref = ask.comparisons, ask.ref_group
    if compare is None and ref is None:
        sets, names = (in_groups, parts) if split else (in_parts, levels)
    else:
        named = (
            {ref} if compare is None else {name for pair in compare for name in pair}
        )
        if split and named and named <= set(parts):
            sets, names = in_groups, parts
        elif named and named <= set(levels):
            sets, names = in_parts, levels
        else:
            of = f"{levels} or of {parts}" if split else f"{levels}"
            which = "`comparisons` takes pairs" if ref is None else "`ref_group` is one"
            raise ValueError(f"{which} of {of}, not {ref or compare}")
    if len(names) < 2:
        raise ValueError(f"There is only {names[0]}: nothing to compare it with")
    against = None
    if ref is not None:
        first = names.index(ref)
        chosen = [(first, i) for i in range(len(names)) if i != first]
        if sets is in_parts:  # so far apart that brackets would pile up
            against = ref
    elif compare is not None:
        if any(len(set(pair)) != 2 or len(pair) != 2 for pair in compare):
            raise ValueError("`comparisons` takes pairs of two different names")
        chosen = sorted(
            {(min(ends), max(ends)) for a, b in compare
             if (ends := (names.index(a), names.index(b)))}
        )  # fmt: skip
    elif ask.method in _OF_TWO:
        chosen = []
    else:
        chosen = list(combinations(range(len(names)), 2))
        if len(chosen) > _MOST:
            raise ValueError(
                f"{len(chosen)} pairs are too many to read: name some with "
                "`comparisons=`, or use method='kruskal' or 'anova' for one p-value"
            )
    whole = sets if ask.method in _OF_TWO else []
    if whole and ask.paired and len(names) < 3:
        raise ValueError("Friedman needs three or more: use method='wilcoxon' for two")
    pairs = [[s[a], s[b]] for s in sets for a, b in chosen]
    if against is None:
        pairs = [sorted(pair) for pair in pairs]
    return whole, _OF_TWO.get(ask.method, ask.method), pairs, against


def _p_value(test: str, paired: bool, samples: list[np.ndarray]) -> float:
    """The p-value, or nan where the values cannot give one."""
    if test in ("kruskal", "anova"):  # a group of one adds to these, one of none not
        samples = [s for s in samples if len(s)]
        if len(samples) < 2 or sum(map(len, samples)) <= len(samples):
            return np.nan
    elif min(map(len, samples)) < 2:
        return np.nan
    scale = 1e-12 * max(np.abs(s).max() for s in samples)  # what rounding leaves
    # without spread SciPy gives 0 or nan
    if paired:
        change = [s - samples[0] for s in samples]
        spread = np.ptp(change[1] if test == "t-test" else np.concatenate(change))
    elif test in ("t-test", "anova"):
        spread = max(map(np.ptp, samples))
    else:
        spread = np.ptp(np.concatenate(samples))
    if spread <= scale:
        return np.nan
    if test == "wilcoxon":
        # as `wilcox.test` of R: exact under 50 values if none are tied, otherwise
        # the normal approximation with its correction
        a, b = samples
        # in steps of what rounding leaves: 0.3 - 0.1 and 0.4 - 0.2 are a tie
        change = np.round((a - b) / scale) if paired else None
        pool = np.r_[a, b] if change is None else np.abs(change)
        tied = len(np.unique(pool)) < len(pool) or (paired and not pool.all())
        how = "exact" if max(len(a), len(b)) < 50 and not tied else "asymptotic"
        if change is not None:
            return float(stats.wilcoxon(change, correction=True, method=how).pvalue)
        return float(stats.mannwhitneyu(a, b, method=how).pvalue)
    return float(_TESTS[test, paired][1](*samples).pvalue)


def _adjusted(p: np.ndarray, how: Adjust) -> np.ndarray:
    """The p-values adjusted for their number, those that are nan left out."""
    out, there = p.copy(), ~np.isnan(p)
    known = p[there]
    if how == "holm":
        order = np.argsort(known)
        steps = known[order] * np.arange(len(known), 0, -1)
        known[order] = np.minimum(np.maximum.accumulate(steps), 1)
    elif how == "bonferroni":
        known = np.minimum(known * len(known), 1)
    elif how != "none" and len(known):
        known = stats.false_discovery_control(known, method=how.lower())
    out[there] = known
    return out


def _p_text(p: float, stars: bool) -> str:
    """A p-value with two digits, or as stars."""
    if np.isnan(p):
        return "n/a"
    if stars:
        return next((s for cut, s in _CUTS.items() if p <= cut), "ns")
    if p < 1e-300:  # the smallest numbers there are lie just under it
        return "p < 10$^{-300}$"
    if p < 0.001:
        digits, power = f"{p:.1e}".split("e")
        return f"p = {digits}\N{MULTIPLICATION SIGN}10$^{{{int(power)}}}$"
    return f"p = {p:#.2g}"


def _wide(texts: Sequence[str]) -> float:
    """Inches of the widest p-value, roughly: powers count as full letters."""
    return _width([re.sub(r"[$^{}]", "", t) for t in texts]) * _SIZE / 6


def _rows(
    marks: list[_Mark], centres: Sequence[float], widths: Sequence[float]
) -> list[int]:
    """A row for every mark, so that none touches another in it.

    Args:
        marks: What is drawn; narrow ones get the lower rows, global ones the top.
        centres: Where the columns are.
        widths: Of the texts, in the unit of `centres`.
    """
    taken: list[list[tuple[float, float]]] = []
    out = [0] * len(marks)
    ends = [(centres[m.columns[0]], centres[m.columns[-1]]) for m in marks]
    order = sorted(
        range(len(marks)),
        key=lambda i: (len(marks[i].columns) > 2, round(np.ptp(ends[i]), 6), ends[i]),
    )
    for i in order:
        low, high = ends[i]
        middle, half = (low + high) / 2, widths[i] / 2
        low, high = min(low, middle - half), max(high, middle + half)
        for row in count():
            if row == len(taken):
                taken.append([])
            if all(high <= a or b <= low for a, b in taken[row]):
                taken[row].append((low, high))
                out[i] = row
                break
    return out


def _heights(marks: list[_Mark], rows: list[int], start: float) -> list[float]:
    """Points over the axes where every row begins, and where the last one ends."""
    heights = [start + _GAP]
    for row in range(max(rows) + 1):
        lines = any(m.bracket for m, r in zip(marks, rows, strict=True) if r == row)
        heights.append(heights[-1] + _TIP * lines + _LINE + _GAP)
    return heights


def _folded(text: str, room: float) -> str:
    """The text in lines no wider than `room` inches."""

    def fold(line: str) -> str:
        # what stays together: `n = 8 per group` and a sign with its number
        stays = r" (?=[=≤]|adjusted|per group|group\))|(?<=[=≤*]) "
        line = re.sub(stays, "\N{NO-BREAK SPACE}", line)
        letters = len(line) * room / (_width([line]) * _SIZE / 6)
        return textwrap.fill(line, max(20, int(letters)), break_on_hyphens=False)

    return "\n".join(map(fold, text.splitlines()))


def _over(ax: Axes, marks: list[_Mark], centres: Sequence[float], start: float) -> None:
    """Write the p-values over the axes, `start` points up, in rows.

    The axes must have their final width. Nothing here changes the limits.
    """
    root: Any = ax.get_figure(root=True)
    inches = ax.get_window_extent().width / root.dpi
    group = inches / np.ptp(ax.get_xlim())  # inches of one group
    where = blended_transform_factory(
        ax.transData,
        Affine2D().scale(1 / 72)
        + ax.figure.dpi_scale_trans
        + ScaledTranslation(0, 1, ax.transAxes),  # ty: ignore[invalid-argument-type]
    )
    texts = [
        ax.text(
            (centres[m.columns[0]] + centres[m.columns[-1]]) / 2, 0, m.text,
            transform=where, ha="center", va="baseline", fontsize=_SIZE, gid="test",
            color=GREY if m.text in ("ref.", "n/a") else INK,
        )
        for m in marks
    ]  # fmt: skip
    air = 2 * _GAP / 72
    widths = [(t.get_window_extent().width / root.dpi + air) / group for t in texts]
    rows = _rows(marks, centres, widths)
    heights = _heights(marks, rows, start)
    inset = _GAP / 2 / 72 / group  # brackets that end on one group stay apart
    for mark, text, row in zip(marks, texts, rows, strict=True):
        foot = heights[row]
        top = foot + _TIP
        # stars hang from the top of their line
        text.set_y(top + _GAP - (1 if text.get_text().startswith("*") else 0))
        if not mark.bracket:
            text.set_y(foot)
            continue
        tips = [centres[c] for c in mark.columns]
        tips[0], tips[-1] = tips[0] + inset, tips[-1] - inset
        x = [t for tip in tips for t in (tip, tip, tip)][: 3 * len(tips)]
        y = [top, foot, top] * len(tips)
        ax.add_artist(
            Line2D(x[1:-1], y[1:-1], transform=where, color=INK, linewidth=0.5,
                   clip_on=False, gid="test", solid_joinstyle="miter")
        )  # fmt: skip
