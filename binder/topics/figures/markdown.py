"""Code-cell options and image paths, shared by the checks in this topic."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from binder.topics.check import Page

# A path that names something other than a file in the repository.
NOT_A_FILE = ("http://", "https://", "data:", "#")

_CELL_OPTION = re.compile(r"^#\|\s*([\w-]+):\s*(.+)$")


@dataclass(frozen=True)
class CodeCell:
    """A code cell. ``start`` and ``end`` are the line numbers of its fences."""

    start: int
    end: int
    options: dict[str, str]  # from its ``#| name: value`` lines


def code_cells(page: Page, opening: str = r"^```\{") -> Iterator[CodeCell]:
    """Yield each code block whose first line matches ``opening``."""
    start = 0
    options: dict[str, str] = {}
    for number, line in enumerate(page.lines, 1):
        text = line.rstrip()
        if not start:
            if re.match(opening, text):
                start, options = number, {}
        elif text == "```":
            yield CodeCell(start, number, options)
            start = 0
        elif option := _CELL_OPTION.match(text):
            options[option[1]] = option[2].strip().strip("\"'")


def image_file(page: Page, source: str) -> Path:
    """Return the file that an image path on ``page`` points to.

    A path that starts with ``/`` begins at ``books/``, or else at the repository root.
    """
    if page.file is None:
        raise ValueError(f"{page.path} was not read from disk, so its images cannot be found")
    if not source.startswith("/"):
        return (page.file.parent / source).resolve()
    books = page.file.parents[len(Path(page.path).parts) - 1]
    in_books = (books / source.lstrip("/")).resolve()
    if in_books.exists():
        return in_books
    return (books.parent / source.lstrip("/")).resolve()
