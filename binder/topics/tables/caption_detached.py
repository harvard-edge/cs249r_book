"""No text between a pipe table and its caption.

Bad::

    | 1 | 2 |

    Some prose.

    : **Caption**: ... {#tbl-id}

Good: the caption is the first thing after the table. Otherwise Quarto does not
attach it, and the reference prints as ``?@tbl-id`` in the PDF.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.tables.markdown import PIPE_ROW_START, starts_pipe_table

_CAPTION = re.compile(r"^:\s+\*?\*?.*\{#tbl-[\w-]+")
_CODE_FENCE = re.compile(r"^\s*```")
_SEARCH_LINES = 8


def find(page: Page) -> Iterator[Finding]:
    """Report each caption that is near its table but not directly after it."""
    lines = page.lines
    in_code = False
    index = 0
    while index < len(lines):
        if _CODE_FENCE.match(lines[index]):
            in_code = not in_code
        elif not in_code and starts_pipe_table(lines, index):
            end = index + 2
            while end < len(lines) and PIPE_ROW_START.match(lines[end]):
                end += 1
            caption = _caption_near(lines, end)
            if caption is None:
                index = end
                continue
            if any(line.strip() for line in lines[end:caption]):
                yield Finding(
                    line=caption + 1,
                    code="table_caption_detached",
                    message=(
                        "Caption with #tbl- label is separated from its pipe table "
                        f"(table ends line {end}) by intervening prose. Move the caption "
                        "immediately after the table or merge the prose into the caption."
                    ),
                    context=lines[caption].strip()[:120],
                )
            index = caption
        index += 1


def _caption_near(lines: list[str], end: int) -> Optional[int]:
    """Return the caption's index if it is the next content or within eight lines."""
    first = next((i for i in range(end, len(lines)) if lines[i].strip()), len(lines))
    if first < len(lines) and _CAPTION.match(lines[first]):
        return first
    window = range(first, min(len(lines), end + _SEARCH_LINES))
    return next((i for i in window if _CAPTION.match(lines[i])), None)


CHECK = Check(
    group="tables",
    name="caption-detached",
    report_name="table-caption-detached",
    description="Pipe-table captions must immediately follow the table (no intervening prose)",
    find=find,
    note="prose between pipe table and its `: caption {#tbl-}` breaks xref",
)
