"""No table caption between two closing ``:::`` fences.

Bad::

    ::: {.content-visible when-format="html"}
    ::: {tbl-colwidths="[50,50]"}
    | row | row |
    :::

    : **Caption**: ... {#tbl-foo}

    :::

Good: put ``tbl-colwidths`` on the caption line and drop the inner div.

Pandoc's EPUB writer cannot attach a caption across the inner fence, so the
label is lost and every ``@tbl-foo`` breaks. This broke the Volume I EPUB on
2026-05-18 (commit 54ca22d7d7). The PDF is not affected.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page

_CAPTION = re.compile(r"^\s*:\s+.*\{#tbl-[A-Za-z0-9_-]+[\s}]")
_CLOSING_FENCE = re.compile(r"^\s*:{3,}\s*$")
_CODE_FENCE = re.compile(r"^\s*(```+|~~~+)")


def find(page: Page) -> Iterator[Finding]:
    """Report each caption whose nearest neighbors are both closing fences."""
    lines = page.lines
    in_code = False
    for index, line in enumerate(lines):
        if _CODE_FENCE.match(line):
            in_code = not in_code
            continue
        if in_code or not _CAPTION.match(line):
            continue
        above = _closing_fence(lines, range(index - 1, -1, -1))
        below = _closing_fence(lines, range(index + 1, len(lines)))
        if above is None or below is None:
            continue
        yield Finding(
            line=index + 1,
            code="table_caption_orphan",
            message=(
                "Caption is sandwiched between two `:::` close fences "
                f"(prev close at line {above + 1}, next close at line {below + 1}). "
                "Pandoc's EPUB writer will orphan the caption and @tbl- refs will go "
                "unresolved. Move `tbl-colwidths` onto the caption attribute and drop "
                "the inner nested div."
            ),
            context=line.strip()[:120],
        )


def _closing_fence(lines: list[str], indexes: range) -> Optional[int]:
    """Return the first non-blank line's index if that line is a closing fence."""
    nearest = next((i for i in indexes if lines[i].strip()), None)
    if nearest is not None and _CLOSING_FENCE.match(lines[nearest]):
        return nearest
    return None


CHECK = Check(
    group="tables",
    name="caption-orphan",
    report_name="table-caption-orphan",
    description="Captions must not sit between two `:::` close fences (EPUB build integrity)",
    find=find,
    note="caption between two `:::` closes breaks EPUB",
)
