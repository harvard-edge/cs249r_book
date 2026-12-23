"""No cell content that breaks a grid table.

Bad inside a grid-table cell: ``&gt;`` (write ``>``), ``\\|`` (write ``\\Vert``),
and ``\\frac`` in a cell that spans several rows (write ``a/b``).

Only grid tables are read, and ``grid-tables`` already rejects those in the book.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.tables.markdown import GridTable, find_grid_tables

_ENTITY = re.compile(r"&(?:gt|lt|amp|quot|apos);")
_FRACTION = re.compile(r"\\d?frac\{|\\frac ")
_DOUBLE_BAR = re.compile(r"(?<!\\lvert)(?<!\\rvert)(?<!\\Vert)\\\|")


def find(page: Page) -> Iterator[Finding]:
    """Report unsafe cells, then a missing caption or label, for each grid table."""
    for table in find_grid_tables(page.lines):
        yield from _unsafe_cells(table)
        yield from _caption_problem(table)


def _unsafe_cells(table: GridTable) -> Iterator[Finding]:
    """Yield one finding for each unsafe piece of text in the table's rows."""
    for offset, line in enumerate(table.lines):
        if not line.startswith("|"):
            continue
        number = table.start + offset + 1
        context = line.rstrip()[:160]
        for entity in _ENTITY.finditer(line):
            yield Finding(
                line=number,
                code="HTML_ENTITY",
                message=(
                    f"HTML entity {entity[0]} found in grid table. "
                    "Quarto grid tables use raw characters, not HTML entities."
                ),
                context=context,
            )
        spans_rows = "".join(table.lines[offset + 1:offset + 2]).startswith("|")
        if spans_rows and _FRACTION.search(line):
            yield Finding(
                line=number,
                code="FRAC_MULTILINE",
                message=(
                    "\\frac in multiline cell may render incorrectly in PDF. "
                    "Consider using (...)/denominator notation instead."
                ),
                context=context,
                severity="warning",
            )
        for _ in _DOUBLE_BAR.finditer(line):
            yield Finding(
                line=number,
                code="BACKSLASH_PIPE",
                message=(
                    "\\| in table cell will be parsed as column separator. "
                    "Use \\Vert for KL divergence double-bar notation."
                ),
                context=context,
            )


def _caption_problem(table: GridTable) -> Iterator[Finding]:
    """Yield a warning when the table has no caption, or a caption with no label."""
    if table.caption is None:
        yield Finding(
            line=table.start + 1,
            code="NO_CAPTION",
            message="Grid table has no caption line (: Caption text {#tbl-name}).",
            context=table.lines[0].rstrip()[:160],
            severity="warning",
        )
    elif not table.labeled:
        yield Finding(
            line=table.caption + 1,
            code="NO_LABEL",
            message="Table caption exists but has no {#tbl-name} label for cross-referencing.",
            context="(caption without label)",
            severity="warning",
        )


CHECK = Check(
    group="tables",
    name="content",
    report_name="table-content",
    description="Grid table content invariants (fracs, HTML entities, escaped pipes)",
    find=find,
    note="fracs, HTML entities, escaped pipes in grid tables",
)
