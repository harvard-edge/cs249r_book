"""Draw the matplotlib figures of a page and measure them.

A page's Python cells run in order, because later cells use what earlier ones define. Each
``plt.show()`` inside a ``::: {#fig-...}`` block measures the figure instead of showing it.
Pages run in parallel, each worker process taking one page at a time. Pages without an error
are remembered in ``.cache/binder``; `run_cache.py` says when they run again.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import io
import multiprocessing
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from binder.cli.core.run_cache import RunCache

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DPI = 100
_MOST_WORKERS = 8
_PART = re.compile(
    r"^::: *\{#(?P<figure>fig-[\w-]+)(?P<attributes>[^}]*)\}"
    r"|^:::+\s*$"
    r"|^```\{python\}\n(?P<code>.*?)^```\s*$",
    re.S | re.M,
)


@dataclass(frozen=True)
class Cell:
    """A Python cell, and the full-width figure block it is in, or ""."""

    figure: str
    code: str


@dataclass(frozen=True)
class Drawing:
    """A figure as drawn: sizes in inches, text in points. ``error`` says why there is none.

    ``width`` is what remains after the empty border is cropped. ``smallest_text`` is None
    for a figure without text. ``figure`` is "" for an error that stopped the whole page.
    """

    figure: str
    width: float = 0.0
    canvas_width: float = 0.0
    smallest_text: Optional[float] = None
    error: str = ""


def figure_cells(text: str) -> list[Cell]:
    """Return a page's Python cells.

    Figures in the margin or with a ``width=`` do not fill the text block, so their cells
    count as being outside a figure.
    """
    cells = []
    figure = ""
    for part in _PART.finditer(text):
        if part["figure"]:
            narrow = "column-margin" in part["attributes"] or "width=" in part["attributes"]
            figure = "" if narrow else part["figure"]
        elif part["code"] is not None:
            cells.append(Cell(figure, part["code"]))
        else:
            figure = ""
    return cells


def draw_figures(pages: Mapping[Path, Sequence[Cell]]) -> dict[Path, list[Drawing]]:
    """Run the cells of each page and return the figures they drew."""
    cache = RunCache("print_scale_v1.json", 2, _REPO_ROOT, code=[Path(__file__)])
    drawn: dict[Path, list[Drawing]] = {}
    keys = {}
    if cache.enabled:
        matplotlib = importlib.metadata.version("matplotlib")
        for page, cells in pages.items():
            parts = [matplotlib, *(f"{cell.figure}\n{cell.code}" for cell in cells)]
            keys[page] = cache.key(page, parts)
            saved = cache.get(keys[page])
            if saved is not None:
                drawn[page] = [Drawing(**fields) for fields in saved]
    fresh = _run({page: cells for page, cells in pages.items() if page not in drawn})
    if cache.enabled:
        cache.add(
            {
                keys[page]: [asdict(drawing) for drawing in drawings]
                for page, drawings in fresh.items()
                if not any(drawing.error for drawing in drawings)
            }
        )
    return drawn | fresh


def _run(pages: Mapping[Path, Sequence[Cell]]) -> dict[Path, list[Drawing]]:
    """Run pages in parallel. A page that fails runs again in a process of its own.

    That rules out an error caused by the pages that its worker ran before it.
    """
    if not pages:
        return {}
    drawn = {}
    with _workers(min(len(pages), os.cpu_count() or 1, _MOST_WORKERS)) as pool:
        running = {page: pool.submit(_draw_page, page, cells) for page, cells in pages.items()}
        for page, result in running.items():
            with contextlib.suppress(BrokenProcessPool):
                drawn[page] = result.result()
    for page, cells in pages.items():
        if page not in drawn or any(drawing.error for drawing in drawn[page]):
            drawn[page] = _run_alone(page, cells)
    return drawn


def _run_alone(page: Path, cells: Sequence[Cell]) -> list[Drawing]:
    with _workers(1) as pool:
        try:
            return pool.submit(_draw_page, page, cells).result()
        except BrokenProcessPool:
            return [Drawing("", error="a cell ended the Python process")]


def _workers(count: int) -> ProcessPoolExecutor:
    """Return worker processes that start clean, as they must not share matplotlib's state."""
    return ProcessPoolExecutor(
        count, mp_context=multiprocessing.get_context("spawn"), initializer=_prepare_worker
    )


def _prepare_worker() -> None:
    os.environ["MPLBACKEND"] = "Agg"
    sys.path[:0] = [str(_REPO_ROOT / "mlsysim"), str(_REPO_ROOT)]


def _draw_page(page: Path, cells: Sequence[Cell]) -> list[Drawing]:
    """Run one page's cells from ``books/``, with their output hidden."""
    import matplotlib
    import matplotlib.pyplot as plt

    drawings: dict[str, Drawing] = {}
    figure = ""

    def measure(*_args: Any, **_kwargs: Any) -> None:
        if figure and figure not in drawings:
            drawings[figure] = _measured(figure, plt.gcf())

    os.chdir(_REPO_ROOT / "books")
    matplotlib.rcdefaults()
    show, plt.show = plt.show, measure
    namespace = {"__name__": "__main__"}
    try:
        for cell in cells:
            figure = cell.figure
            try:
                with (
                    warnings.catch_warnings(),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    warnings.simplefilter("ignore")
                    exec(compile(cell.code, f"{page}:{figure}", "exec"), namespace)
            except (Exception, SystemExit) as exc:  # `check code --scope exec` covers other cells
                if figure:
                    drawings[figure] = Drawing(figure, error=repr(exc)[:160])
            plt.close("all")
    finally:
        plt.show = show
    return list(drawings.values())


def _measured(name: str, figure: Any) -> Drawing:
    image = io.BytesIO()
    figure.savefig(image, format="png", dpi=_DPI, bbox_inches="tight")
    pixels = int.from_bytes(image.getvalue()[16:20], "big")  # where a PNG file keeps its width
    return Drawing(
        name,
        width=pixels / _DPI,
        canvas_width=float(figure.get_size_inches()[0]),
        smallest_text=min(_text_sizes(figure), default=None),
    )


def _text_sizes(figure: Any) -> Iterator[float]:
    """Yield the size of each text that prints. Transparent text only reserves room."""
    texts = list(figure.texts)
    for axes in figure.axes:
        texts += [*axes.texts, axes.xaxis.label, axes.yaxis.label, axes.title]
        texts += [*axes.get_xticklabels(), *axes.get_yticklabels()]
        legend = axes.get_legend()
        if legend:
            texts += legend.get_texts()
    for text in texts:
        if text.get_visible() and text.get_alpha() != 0 and text.get_text().strip():
            yield float(text.get_fontsize())
