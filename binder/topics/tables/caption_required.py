"""Every pipe table has a caption and a ``{#tbl-...}`` label.

Good::

    | **A** | **B** |
    |:------|:------|
    | 1     | 2     |

    : **Title**: Explanation. {#tbl-id}

Tables inside callouts need one too: a callout title cannot be cited. That
exception was removed after the 2026-05 release. Older violations are listed in
``captions_baseline.json``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.captions import UNCAPTIONED_PAGES
from binder.topics.check import Check, Finding, Page
from binder.topics.tables.markdown import (
    LABELED_CAPTION,
    PIPE_ROW,
    follows_table,
    is_prose,
    starts_pipe_table,
)

_ANY_CAPTION = re.compile(r"^\s*:\s+\S", re.M)


def find(page: Page) -> Iterator[Finding]:
    """Report each table with no caption, or with a caption that has no label."""
    lines = page.lines
    prose = is_prose(lines)
    index = 0
    while index < len(lines):
        if not prose[index] or not starts_pipe_table(lines, index):
            index += 1
            continue
        end = index + 2
        while end < len(lines) and PIPE_ROW.match(lines[end]):
            end += 1
        nearby = _nearby_text(lines, index, end)
        if not _ANY_CAPTION.search(nearby):
            yield Finding(
                line=index + 1,
                code="table_missing_caption",
                message=(
                    "Pipe table in body prose has no caption line. Add: "
                    "`: **Title**: explanation. {#tbl-X}` after the table, then "
                    "reference it with `@tbl-X` in prose."
                ),
                context=lines[index].strip()[:120],
            )
        elif not LABELED_CAPTION.search(nearby):
            yield Finding(
                line=index + 1,
                code="table_caption_missing_label",
                message=(
                    "Pipe table caption is missing a {#tbl-X} label, so the table "
                    "cannot be cross-referenced. Add the label."
                ),
                context=lines[index].strip()[:120],
            )
        index = end


def _nearby_text(lines: list[str], start: int, end: int) -> str:
    """Return the text around a table where its caption could be.

    Text above counts as well, so a misplaced caption is reported once, by
    ``caption-position``, and not also as missing here. A caption that already
    belongs to another table does not count.
    """
    after: list[str] = []
    for index in range(end, len(lines)):
        if len(after) == 5 or starts_pipe_table(lines, index):
            break
        if lines[index].strip():
            after.append(lines[index])
    before: list[str] = []
    for index in range(start - 1, -1, -1):
        text = lines[index].strip()
        if len(before) == 3 or text.startswith(("#", "```", "|")):
            break
        if _ANY_CAPTION.match(lines[index]):
            if not follows_table(lines, index):
                before.append(lines[index])
            break
        if text:
            before.append(lines[index])
    return "\n".join(after + before)


CHECK = Check(
    group="tables",
    name="caption-required",
    report_name="table-caption-required",
    description=(
        "Pipe tables must carry a caption + #tbl- label "
        "(skipping frontmatter and backmatter)"
    ),
    find=find,
    note="body-prose pipe tables need : caption {#tbl-X}",
    skip=UNCAPTIONED_PAGES,
    baseline="table_caption_required",
)
