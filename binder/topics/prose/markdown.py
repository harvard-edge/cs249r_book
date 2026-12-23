"""Find the prose on a page. Shared by the checks in this topic."""

from __future__ import annotations

import re
from typing import Iterable, Iterator, Sequence

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Page

NumberedLines = Iterable[tuple[int, str]]

INLINE_CODE = re.compile(r"`[^`]*`")
DISPLAY_MATH = re.compile(r"(?<!\\)\$\$.*?(?<!\\)\$\$")
INLINE_MATH = re.compile(r"(?<!\\)\$[^$\n]*(?<!\\)\$")
INDEX = re.compile(r"\\index\{[^}]*\}")
URL = re.compile(r"https?://\S+|www\.\S+")
COMMENT = re.compile(r"<!--.*?-->")

_NUMBERED_ITEM = re.compile(r"\d+[.)]\s")
_NOT_A_PARAGRAPH = ("|", ">", "#", ":::", "---", "![", "- ", "* ", "+ ", "\\", "%", "<!--")


def blank(line: str, *patterns: re.Pattern[str]) -> str:
    """Replace each match with spaces, so that positions in the line stay the same."""
    for pattern in patterns:
        line = pattern.sub(lambda match: " " * len(match[0]), line)
    return line


def body_lines(lines: Sequence[str]) -> Iterator[tuple[int, str]]:
    """Yield the 1-based number and text of each line outside front matter and code."""
    start = 0
    if lines and lines[0].strip() == "---":
        ends = (i for i in range(1, len(lines)) if lines[i].strip() == "---")
        start = next(ends, len(lines)) + 1
    for number, line in lines_outside_code(lines[start:]):
        yield number + start, line


def outside_display_math(lines: NumberedLines) -> Iterator[tuple[int, str]]:
    """Drop each block of display math, from its opening ``$$`` line to its closing one."""
    inside = False
    for number, line in lines:
        if line.count("$$") % 2:
            inside = not inside
        elif not inside:
            yield number, line


def outside_comments(lines: NumberedLines) -> Iterator[tuple[int, str]]:
    """Drop lines that start with an HTML comment, and the rest of a longer comment."""
    inside = False
    for number, line in lines:
        if inside:
            inside = "-->" not in line
        elif line.lstrip().startswith("<!--"):
            inside = "-->" not in line
        else:
            yield number, line


def paragraph_lines(page: Page) -> Iterator[tuple[int, str, str]]:
    """Yield ``(number, prose, line)`` for each line of a paragraph.

    Code, math, index entries, and URLs are blank in ``prose``. Headings, lists,
    tables, quotes, and ``:::`` lines are left out.
    """
    for number, line in outside_display_math(body_lines(page.lines)):
        text = line.strip()
        if text and not text.startswith(_NOT_A_PARAGRAPH) and not _NUMBERED_ITEM.match(text):
            yield number, blank(line, INLINE_CODE, DISPLAY_MATH, INLINE_MATH, INDEX, URL), line


def excerpt(line: str, start: int, end: int, before: int = 10, after: int = 10) -> str:
    """Return the text around ``line[start:end]``."""
    return line[max(0, start - before) : end + after].strip()


def replace_spans(line: str, edits: Iterable[tuple[int, int, str]]) -> str:
    """Return the line with each ``(start, end, text)`` edit made."""
    for start, end, text in sorted(edits, reverse=True):
        line = line[:start] + text + line[end:]
    return line
