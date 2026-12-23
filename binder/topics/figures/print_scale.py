"""Plots print at the size they were drawn, with text that can be read.

A figure is scaled to the width of the text. If its image is wider than that, everything in
it shrinks, so 10-point labels may print at 6 points. The width depends on ``figsize`` and on
labels that stick out of the axes.

Bad, about twice as wide as the page::

    fig, ax = plt.subplots(figsize=(12, 3))

Good::

    fig, ax = plt.subplots(figsize=(6.5, 3))

The limits are in ``mlsysim/mlsysim/viz/style.py``, beside the font sizes. The check runs the
Python cells of each page, so it is not part of a plain ``check figures``. The commit hook
runs it on changed chapters.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

from binder.cli.core.figure_runner import Cell, Drawing, draw_figures, figure_cells
from binder.topics.check import Check, Finding, Page

_NEW_FIGURE = re.compile(r"\bplt\.(subplots|figure)\(")
_SETS_STYLE = re.compile(r"\b(setup_plot|set_book_style|plot_\w+|bar_compare)\(")


def _style() -> Any:
    """Import the module that sets the size of figures and their text."""
    folder = str(Path(__file__).resolve().parents[3] / "mlsysim")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from mlsysim.viz import style  # slow to import

    return style


def _is_unstyled(cells: Sequence[Cell], figure: str) -> bool:
    """Return True if a figure looks however the last styled cell left matplotlib."""
    return any(
        cell.figure == figure
        and _NEW_FIGURE.search(cell.code)
        and not _SETS_STYLE.search(cell.code)
        for cell in cells
    )


def _faults(drawing: Drawing, unstyled: bool, style: Any) -> Iterator[tuple[str, str]]:
    """Yield the code and message of each problem with one figure."""
    name = drawing.figure
    if drawing.error:
        yield "figure-exec", f"{name}: cell raised {drawing.error}"
        return
    if unstyled:
        yield (
            "raw-figure",
            f"{name}: plt.subplots/plt.figure without setup_plot() or set_book_style()",
        )
    smallest, largest = style.PRINT_SCALE_RANGE
    scale = style.PRINT_TEXT_WIDTH_IN / drawing.width
    if not smallest <= scale <= largest:
        yield (
            "print-scale",
            f"{name}: prints at {scale:.2f}x (cropped {drawing.width:.2f} in, figsize width "
            f"{drawing.canvas_width:.1f} in); 10 pt text prints at {10 * scale:.1f} pt. Target "
            f"{smallest:.2f}-{largest:.2f}x, a cropped width near "
            f"{style.PRINT_TEXT_WIDTH_IN / 0.9:.1f} in.",
        )
    if drawing.smallest_text is not None and drawing.smallest_text < style.MIN_FONT_PT:
        yield (
            "figure-font",
            f"{name}: text set at {drawing.smallest_text:g} pt (prints at "
            f"{drawing.smallest_text * scale:.1f} pt); minimum is {style.MIN_FONT_PT:g} pt",
        )


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report figures that print too small, too large, or not at all."""
    plotted = {}
    for page in pages:
        cells = figure_cells(page.text)
        if any(cell.figure for cell in cells):
            plotted[page.file] = page, cells
    if not plotted:
        return
    drawn = draw_figures({file: cells for file, (_, cells) in plotted.items()})
    style = _style()
    for file, (page, cells) in plotted.items():
        for drawing in drawn[file]:
            if not drawing.figure:
                message = f"No figure was measured: {drawing.error}"
                yield page, Finding(1, "figure-exec", message, severity="warning")
                continue
            line = page.text[: page.text.index("{#" + drawing.figure)].count("\n") + 1
            for code, message in _faults(drawing, _is_unstyled(cells, drawing.figure), style):
                yield page, Finding(line, code, message, severity="warning")


CHECK = Check(
    group="figures",
    name="print-scale",
    report_name="figure-print-scale",
    description="Matplotlib print scale and font floor (limits from mlsysim.viz.style)",
    find_across=find_across,
    note="matplotlib body figures print at 0.80-1.05x, text >= 9 pt, styled",
    default=False,
)
