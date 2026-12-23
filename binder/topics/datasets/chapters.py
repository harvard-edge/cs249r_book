"""How a chapter reads its datasets."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, NamedTuple, Optional

from binder.cli.core.qmd import iter_python_cells
from binder.topics.check import Finding, Page
from binder.topics.datasets.files import Dataset, is_dataset, repo_root, targets
from binder.topics.datasets.links import ANCHOR

_LOADED = re.compile(r"""\bload_series\(\s*["']([^"']+)["']""")
_DRAWN = re.compile(r"^\s*%\s*Source:\s*(books/vol\d+/\S+\.csv)\b")
_LOADED_BY_VARIABLE = re.compile(r"""(?<!def )\bload_series\(\s*(?!["'\s])[^)\n]+""")
_OTHER_READER = re.compile(
    r"\b(?:"
    r"(?:pd|pandas|pl|polars)\s*\.\s*read_(?:csv|tsv|table|parquet|feather|excel|fwf|orc)"
    r"|csv\s*\.\s*(?:reader|DictReader)"
    r"|(?:np|numpy)\s*\.\s*(?:loadtxt|genfromtxt|fromfile|load)"
    r"|pickle\s*\.\s*load"
    r"|pyarrow\s*\.\s*csv"
    r")\s*\("
    r"""|\b(?:open|Path)\s*\([^)\n]*\.(?:csv|tsv|parquet|npz|npy)["']"""
)
_FIGURE_OPENS = re.compile(r"(:{3,})\s*\{#((?:fig|tbl)-[^\s}]+)")


class Use(NamedTuple):
    """One place where a chapter reads a file of data."""

    line: int
    path: str
    figure: Optional[str]  # the figure or table around it


def uses(page: Page) -> Iterator[Use]:
    """Yield each ``load_series("...")``, and each ``% Source:`` line of a drawing."""
    fence = figure = None
    for number, line in enumerate(page.lines, 1):
        if figure is None and (opened := _FIGURE_OPENS.match(line)):
            fence, figure = opened.groups()
        elif line.rstrip() == fence:
            fence = figure = None
        if "load_series(" not in line and "Source:" not in line:
            continue
        for path in _LOADED.findall(line) + _DRAWN.findall(line):
            yield Use(number, path, figure)


def loaded_dataset(page: Page, path: str) -> Optional[Dataset]:
    """Return the dataset a chapter means by *path*, or None if there is no such file."""
    for folder in (page.file.parent, page.root, repo_root(page)):
        file = (folder / path).resolve()
        if file.is_file():
            books = page.root.resolve()
            inside = file.is_relative_to(books)
            return Dataset(Page(str(file.relative_to(books) if inside else file), "", file))
    return None


def chapter_problems(page: Page) -> Iterator[Finding]:
    """Report data that a chapter reads in a way the other rules cannot follow."""
    for cell in iter_python_cells(page.text):
        for number, line in enumerate(cell.code.splitlines(), cell.body_start_line):
            if line.lstrip().startswith("#"):
                continue
            for reader in _OTHER_READER.finditer(line):
                yield _finding(
                    page,
                    number,
                    "qmd_bypass_series_loader",
                    f"{reader.group().strip()!r} reads a file without load_series().",
                )
            if _LOADED_BY_VARIABLE.search(line):
                yield _finding(
                    page,
                    number,
                    "qmd_dynamic_load_series",
                    "load_series() is given a variable, so no check can tell which file it reads.",
                )
    for use in uses(page):
        if problem := _use_problem(page, use):
            yield _finding(page, use.line, *problem)


def _use_problem(page: Page, use: Use) -> Optional[tuple[str, str]]:
    """Return the code and message for a file that is missing, misplaced, or not told of its use."""
    dataset = loaded_dataset(page, use.path)
    if dataset is None:
        return "missing_figure_series", f"{use.path} does not exist."
    if not is_dataset(dataset.page.path):
        return "stray_chapter_dataset", f"{use.path} is not in a chapter's data/ folder."

    listed, volume = targets(dataset), Path(page.path).parts[0]
    if use.figure:
        if not listed or f"{volume}:{use.figure}" in listed:
            return None
        user = f"{volume}:{use.figure}"
    else:
        if not listed or any(f"{volume}:{name}" in listed for name in ANCHOR.findall(page.text)):
            return None
        user = f"anything in {Path(page.path).name}"
    return (
        "series_unlisted_figure_consumer",
        f"{dataset.name} does not list {user} in its '# Figures:' line.",
    )


def _finding(page: Page, line: int, code: str, message: str) -> Finding:
    return Finding(
        line=line, code=code, message=message, context=page.lines[line - 1].strip()[:140]
    )
