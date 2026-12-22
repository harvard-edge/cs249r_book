"""Inline Python is written so that Quarto fills it in, and sits where it can.

Bad, because each prints as literal text or breaks the page:

    {python} Cost.total_str           no backticks
    ${python} Cost.total_str`         a dollar sign for a backtick
    $x = `{python} Cost.total_str`$   inside math
    | `{python} Cost.total_str` |     inside a grid table

Good:

    `{python} Cost.total_str`

References in headings, and raw numbers beside a LaTeX operator, are warnings.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.cli.core.validation_types import (
    GRID_TABLE_SEP_PATTERN,
    _inline_python_latex_operator_warnings,
    _inline_python_math_spans,
)
from binder.topics.check import Check, Finding, Page

_MALFORMED = (
    (
        "missing_backtick",
        re.compile(r"(?<!`)(\{python\}\s+\w+`)"),
        "Missing opening backtick before {python}",
    ),
    (
        "dollar_as_backtick",
        re.compile(r"\$\{python\}\s+\w+`"),
        "Dollar sign used instead of backtick before {python}",
    ),
    (
        "display_math",
        re.compile(r"\$\$[^$]*`?\{python\}"),
        "Inline Python inside $$...$$ display math",
    ),
)
_UNWRAPPED = re.compile(r"(?<!`)\{python\}\s+\w+")


def lines_in_grid_tables(page: Page) -> set[int]:
    """Return the numbers of the lines inside ``+---+`` tables."""
    found, inside = set(), False
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        if GRID_TABLE_SEP_PATTERN.match(text):
            inside = True
        elif text and not text.startswith("|"):
            inside = False
        if inside:
            found.add(number)
    return found


def _is_inside_backticks(line: str, position: int) -> bool:
    """Return True when an odd number of backticks comes before a position."""
    return line[:position].count("`") % 2 == 1


def find(page: Page) -> Iterator[Finding]:
    """Report inline Python that will not render, or may not."""
    in_grid = lines_in_grid_tables(page)
    for number, line in lines_outside_code(page.lines):
        if "{python}" not in line:
            continue
        text = line.strip()
        for code, pattern, message in _MALFORMED:
            for match in pattern.finditer(line):
                yield Finding(number, code, message, match[0][:160])
        for reference in _inline_python_latex_operator_warnings(line):
            yield Finding(
                line=number,
                code="latex_adjacent_raw",
                message="Non-canonical inline Python adjacent to LaTeX operator",
                context=reference[:160],
                severity="warning",
            )
        for span in _inline_python_math_spans(line):
            yield Finding(
                line=number,
                code="python_in_math",
                message="Inline Python inside $...$ math can render incorrectly",
                context=span[:160],
            )
        if number in in_grid and "`{python}" in line:
            yield Finding(
                line=number,
                code="grid_table_python",
                message="Inline Python in grid table; convert to pipe table",
                context=text[:160],
            )
        if text.startswith("#|"):
            continue
        for match in _UNWRAPPED.finditer(line):
            if not _is_inside_backticks(line, match.start()):
                yield Finding(
                    line=number,
                    code="unwrapped_python",
                    message="Inline Python has no backticks, so it prints as literal text",
                    context=match[0][:120],
                )
        if text.startswith("#") and "`{python}" in line:
            yield Finding(
                line=number,
                code="python_in_heading",
                message="Inline Python in heading breaks contents pages, bookmarks, and PDF",
                context=text[:120],
                severity="warning",
            )


CHECK = Check(
    group="refs",
    name="inline-python",
    report_name="inline-python",
    description="Validate inline Python syntax and placement",
    find=find,
    default=False,
)
