"""Run a page's Python cells and report the first one that fails.

A page that runs without error is remembered in ``.cache/binder``, so it is not run again
until its cells, its data files, or MLSysIM change. ``BINDER_NO_CACHE=1`` runs it anyway.
`cell_exec.py` runs cells to read the values they compute.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from binder.cli.core.qmd import iter_fenced_blocks
from binder.cli.core.run_cache import RunCache


@dataclass(frozen=True)
class CellFailure:
    """The first cell on a page that raises an error. ``line`` is its opening fence."""

    line: int
    message: str
    context: str


def first_failure(path: Path, text: str) -> Optional[CellFailure]:
    """Run the cells of the page at *path* in order, stopping at the first that fails."""
    blocks = [b for b in iter_fenced_blocks(text) if b.info.startswith("{python}")]
    cells = [(block.start_line, block.body) for block in blocks]
    if not cells:
        return None
    repo_root = Path(__file__).resolve().parents[3]
    cache = RunCache("code_exec_v1.json", 2, repo_root, code=[Path(__file__)])
    if not cache.enabled:
        return _run(cells, repo_root)
    key = cache.key(path, [code for _, code in cells])
    if cache.get(key):
        return None
    failure = _run(cells, repo_root)
    if failure is None:
        cache.add({key: True})
    return failure


def _run(cells: List[Tuple[int, str]], repo_root: Path) -> Optional[CellFailure]:
    """Run cells in one namespace from ``books/``, with their output hidden."""
    for folder in (str(repo_root / "mlsysim"), str(repo_root)):
        if folder not in sys.path:
            sys.path.insert(0, folder)
    os.environ.setdefault("MPLBACKEND", "Agg")
    namespace: dict = {}
    started_in = os.getcwd()
    try:
        os.chdir(repo_root / "books")
        for index, (line, code) in enumerate(cells):
            try:
                with (
                    warnings.catch_warnings(),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    warnings.simplefilter("ignore")
                    exec(code, namespace)
            except (Exception, SystemExit) as exc:
                # Later cells use what this one defines, so running them says nothing.
                source = (text.strip() for text in code.splitlines())
                first = next((text for text in source if text and not text.startswith("#|")), "")
                message = f"Block {index} failed: {type(exc).__name__}: {exc}"
                return CellFailure(line, message, first)
        return None
    finally:
        pyplot = sys.modules.get("matplotlib.pyplot")
        if pyplot is not None:
            pyplot.close("all")
        os.chdir(started_in)
