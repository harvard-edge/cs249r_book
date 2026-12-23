"""Find a page's Python cells and the names they define.

The book computes its numbers in LEGO cells: one class, in four numbered stages.

    # ┌── LEGO ───────────────
    class TrainingCost:
        # ┌── 1. LOAD ────      inputs
        # ┌── 2. EXECUTE ─      arithmetic
        # ┌── 3. GUARD ───      check() calls that protect what the prose claims
        # ┌── 4. OUTPUT ──      the strings that the prose displays
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Iterator, Optional

from binder.cli.core.qmd import iter_fenced_blocks
from binder.topics.check import Page

_STAGES = "LOAD|EXECUTE|COMPUTE|GUARD|ASSERT|OUTPUT|EXPORT"
_STAGE = re.compile(rf"\s*#.*?\b([1-4])\.\s*(?:{_STAGES})\b", re.IGNORECASE)
_CLASS = re.compile(r"\s*class\s+(\w+)")
_ASSIGNMENT = re.compile(r"\s*(\w+(?:\s*,\s*\w+)*)\s*=")


@dataclass(frozen=True)
class Cell:
    """One ```` ```{python} ```` cell. ``line`` is the line of its opening fence."""

    line: int
    source: str

    def numbered(self) -> Iterator[tuple[int, str]]:
        """Yield (line number on the page, line) for each line of the cell."""
        return enumerate(self.source.splitlines(), self.line + 1)

    def tree(self) -> ast.Module:
        """Parse the cell; one that does not parse is empty, since python-syntax reports it."""
        try:
            return ast.parse(self.source)
        except SyntaxError:
            return ast.Module(body=[], type_ignores=[])

    def classes(self) -> list[ast.ClassDef]:
        """Return the classes defined at the top level of the cell."""
        return [node for node in self.tree().body if isinstance(node, ast.ClassDef)]

    def names(self) -> set[str]:
        """Return every class and variable that the cell defines, at any depth."""
        found = set()
        for line in self.source.splitlines():
            if match := _CLASS.match(line):
                found.add(match[1])
            elif match := _ASSIGNMENT.match(line):
                found.update(re.split(r"\s*,\s*", match[1]))
        return found


def cells(page: Page) -> Iterator[Cell]:
    """Yield the Python cells of a page, but not those shown as examples in other code."""
    for block in iter_fenced_blocks(page.text):
        if block.info.startswith("{python}"):
            yield Cell(block.start_line, block.body)


def stage(line: str) -> Optional[int]:
    """Return the number of the stage that a comment opens: 4 for ``# ┌── 4. OUTPUT``."""
    match = _STAGE.match(line)
    return int(match[1]) if match else None
