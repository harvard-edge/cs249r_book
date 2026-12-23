"""Use pipe tables, not grid tables.

Bad::

    +-------+-------+
    | A     | B     |
    +=======+=======+

Good::

    | A | B |
    |---|---|
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.tables.markdown import find_grid_tables


def find(page: Page) -> Iterator[Finding]:
    """Report each grid table that has a ``+===+`` header border."""
    for table in find_grid_tables(page.lines):
        if not any("=" in line for line in table.lines):
            continue
        row = next((line for line in table.lines if line.startswith("|")), "")
        preview = row[:60] + "..." if len(row) > 60 else row
        yield Finding(
            line=table.start + 1,
            code="grid-table",
            message=f"Grid table ({len(table.lines)} lines): {preview}",
            suggestion="Rewrite it as a pipe table (| a | b | rows with a |---| separator).",
        )


CHECK = Check(
    group="tables",
    name="grid-tables",
    report_name="grid-tables",
    description="Grid tables (prefer pipe tables)",
    find=find,
    note="prefer pipe tables",
)
