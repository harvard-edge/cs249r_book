"""A caption is a bold title, a colon, and a sentence.

Bad:  ``**Memory wall.** compute grows faster``
Good: ``**Memory Wall**: Compute grows faster than bandwidth.``

The title is in headline case, like a chapter title. The rule covers the captions of
figures, tables, and listings, including those inside callouts.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.heading_case import transform_headline_case
from binder.topics.check import Check, Finding, Page

_ATTRIBUTE = re.compile(r'\b(fig-cap|tbl-cap|lst-cap)\s*=\s*"([^"]*)"')
_CAPTION_LINE = re.compile(r"^\s*:\s+(.+?)\s+\{#(fig|tbl|lst)-[\w-]+")
_CELL_OPTION = re.compile(r"^\s*(?:#|%%)\|\s*(fig-cap|tbl-cap|lst-cap)\s*:\s*(.*?)\s*$")
# The title may be followed by index entries: **Title**\index{Title}: Sentence.
_TITLE_AND_TEXT = re.compile(r"^\*\*([^*\n]+)\*\*(?:\\index\{[^}\n]+\})*:\s+(\S.*)$")


def find(page: Page) -> Iterator[Finding]:
    """Report each caption that does not follow the form."""
    for line, kind, caption in _captions(page):
        for code, problem in _problems(caption):
            yield Finding(
                line=line,
                code=code,
                message=f"{kind} {problem}",
                context=page.lines[line - 1].strip()[:160],
            )


def _captions(page: Page) -> Iterator[tuple[int, str, str]]:
    """Yield the line, kind, and text of each caption."""
    in_code = False
    for number, line in enumerate(page.lines, 1):
        if line.startswith("```"):
            in_code = not in_code
        elif match := _CELL_OPTION.match(line):
            yield number, match[1], match[2].strip().strip("'\"")
        elif not in_code:
            for kind, caption in _ATTRIBUTE.findall(line):
                yield number, kind, caption.strip()
            if match := _CAPTION_LINE.match(line):
                yield number, f"{match[2]}-caption", match[1].strip()


def _problems(caption: str) -> Iterator[tuple[str, str]]:
    """Yield a code and a message for each way the caption breaks the form."""
    if not caption.startswith("**"):
        yield (
            "caption_head_missing_bold",
            "must start with a bold caption head: **Bold Title**: Explanation",
        )
        return
    match = _TITLE_AND_TEXT.match(caption)
    if not match:
        yield (
            "caption_head_separator",
            "must use colon outside bold: **Bold Title**: Explanation",
        )
        return
    title, text = match[1].strip(), match[2]
    if title.endswith((".", ":", ";", "!", "?")):
        yield (
            "caption_head_terminal_punctuation",
            "caption head should not end with punctuation inside bold",
        )
    expected = transform_headline_case(title)
    if title != expected:
        yield "caption_head_case", f"title should be in headline case: **{expected}**"
    if re.match(r"[a-z]", text):
        yield (
            "caption_body_lowercase_after_colon",
            "caption text after the colon should begin as a sentence",
        )
    if "**" in text:
        yield (
            "caption_body_extra_bold",
            "caption body should be plain prose; only the leading caption head is bold",
        )


CHECK = Check(
    group="figures",
    name="caption-heads",
    report_name="caption-heads",
    description="Check figure, table, and listing caption heads use **Bold Title**: Explanation",
    find=find,
    note="fig-cap/tbl-cap/lst-cap use **Bold Title**: Explanation",
)
