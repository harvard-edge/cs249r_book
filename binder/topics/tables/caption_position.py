"""A pipe table's caption goes below the table.

Bad::

    : **Caption**: Explanation. {#tbl-id}

    | **A** | **B** |
    |:------|:------|
    | 1     | 2     |

Good: the same caption line, moved under the last row. Both render, but one
order everywhere lets layout tools pair each caption with its table.
"""

from __future__ import annotations

from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.tables.markdown import (
    LABELED_CAPTION,
    PIPE_ROW_START,
    is_prose,
    starts_pipe_table,
)


def find(page: Page) -> Iterator[Finding]:
    """Report each labeled caption that sits above a table."""
    lines = page.lines
    for index, prose in enumerate(is_prose(lines)):
        if not prose or not LABELED_CAPTION.match(lines[index]):
            continue
        if _follows_table(lines, index):
            continue
        table = _table_below(lines, index)
        if table is None:
            continue
        yield Finding(
            line=index + 1,
            code="table_caption_before_pipe_table",
            message=(
                "Pipe-table caption appears before the table "
                f"(table header starts at line {table + 1}). "
                "Move the caption below the final table row."
            ),
            context=lines[index].strip()[:120],
            suggestion=(
                "Use the canonical order: pipe table first, then "
                "`: **Title**: explanation. {#tbl-id}`."
            ),
        )


def _follows_table(lines: list[str], caption: int) -> bool:
    """True when the nearest content above the caption is a table row."""
    for line in reversed(lines[:caption]):
        text = line.strip()
        if text and not text.startswith(("\\index{", ":::")):
            return PIPE_ROW_START.match(line) is not None
    return False


def _table_below(lines: list[str], caption: int) -> Optional[int]:
    """Return the header index of a table within seven lines below the caption."""
    for index in range(caption + 1, min(len(lines), caption + 8)):
        text = lines[index].strip()
        if text and not text.startswith(":::"):
            return index if starts_pipe_table(lines, index) else None
    return None


CHECK = Check(
    group="tables",
    name="caption-position",
    report_name="table-caption-position",
    description="Pipe-table captions must appear below the table body",
    find=find,
    note="pipe-table captions belong below the table",
    skip=("/frontmatter/",),
)
