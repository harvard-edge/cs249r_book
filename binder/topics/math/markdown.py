"""Find cells, tables, and prose on a page. Shared by the checks in this topic."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Iterator, Optional, Sequence

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Page

INLINE_CODE = re.compile(r"`[^`]*`")
INLINE_MATH = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$")
CAPTION_ATTRIBUTES = ("fig-cap=", "tbl-cap=", "fig-alt=", "tbl-alt=", "alt=", "title=")

_CELL_START = re.compile(r"([ \t]*)```+\s*\{python\}")
_CELL_END = re.compile(r"[ \t]*```+\s*$")
_TABLE_ROW = re.compile(r"\s*\|.+\|\s*$")
_TABLE_RULE = re.compile(r"\s*\|[\s:|-]+\|\s*$")


@dataclass(frozen=True)
class Cell:
    """One ``{python}`` cell. ``first`` is the page line of ``lines[0]``."""

    first: int
    lines: tuple[str, ...]

    @cached_property
    def tree(self) -> Optional[ast.Module]:
        """The parsed code, or None if it is not plain Python, as with notebook magics."""
        try:
            return ast.parse("\n".join(self.lines))
        except SyntaxError:
            return None

    def page_line(self, node: ast.expr | ast.stmt) -> int:
        """Return the page line where a node of ``tree`` starts."""
        return self.first + node.lineno - 1


def split_cells(page: Page) -> tuple[list[Cell], list[tuple[int, str]]]:
    """Return the page's ``{python}`` cells, and its other lines with their numbers.

    Lines end only at a newline. ``str.splitlines`` also ends them at form feeds,
    which would turn the rest of a comment into code.
    """
    cells: list[Cell] = []
    others: list[tuple[int, str]] = []
    code: list[str] = []
    first, indent = 0, ""
    for number, line in enumerate(page.text.split("\n"), 1):
        line = line.rstrip("\r")
        if first and _CELL_END.match(line):
            cells.append(Cell(first, tuple(code)))
            first = 0
        elif first:
            code.append(line.removeprefix(indent))
        elif start := _CELL_START.match(line):
            first, indent, code = number + 1, start[1], []
        else:
            others.append((number, line))
    if first:
        cells.append(Cell(first, tuple(code)))
    return cells, others


def cell_lines(page: Page) -> Iterator[tuple[int, str]]:
    """Yield the number and text of each line inside a ``{python}`` cell."""
    for cell in split_cells(page)[0]:
        yield from enumerate(cell.lines, cell.first)


def called_name(node: ast.AST) -> str:
    """Return ``f`` for a call to ``f(...)`` or ``module.f(...)``, otherwise ``""``."""
    function = node.func if isinstance(node, ast.Call) else None
    if isinstance(function, ast.Attribute):
        return function.attr
    return function.id if isinstance(function, ast.Name) else ""


def table_rows(lines: Sequence[str]) -> Iterator[int]:
    """Yield the index of each header and body row of a pipe table."""
    outside_code = {number - 1 for number, _ in lines_outside_code(lines)}
    in_table = False
    for i, line in enumerate(lines):
        if i not in outside_code or not _TABLE_ROW.match(line):
            in_table = False
            continue
        if not in_table:
            in_table = i + 1 < len(lines) and bool(_TABLE_RULE.match(lines[i + 1]))
        if in_table and not _TABLE_RULE.match(line):
            yield i


def text_with_units(page: Page) -> Iterator[tuple[int, str, str]]:
    """Yield ``(number, prose, line)`` for each line where unit style applies.

    Tables and code are left out. Math and inline code are blank in ``prose``, and
    positions in it match positions in ``line``.
    """
    for number, line in lines_outside_code(page.lines):
        if not line.lstrip().startswith("|"):
            prose = line
            for pattern in (INLINE_MATH, INLINE_CODE):
                prose = pattern.sub(lambda match: "\x00" * len(match[0]), prose)
            yield number, prose, line


def excerpt(line: str, start: int, end: int, before: int = 10, after: int = 10) -> str:
    """Return the text around ``line[start:end]``."""
    return line[max(0, start - before) : end + after].strip()
