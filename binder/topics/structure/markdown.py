"""Find the headings of a page and the settings in its front matter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from binder.cli.core.protected_contexts import LineWalker
from binder.topics.check import Page

_HEADING = re.compile(r"(#{1,6})\s+(.+?)\s*(\{[^{}]*\})?\s*$")
PURPOSE = re.compile(r"## Purpose\b")
HOOK_QUESTION = re.compile(r"_[A-Z][^_]+\?_")


@dataclass(frozen=True)
class Heading:
    """A heading, such as ``## Memory {#sec-memory .unnumbered}``."""

    line: int
    level: int
    text: str
    attributes: str  # "{#sec-memory .unnumbered}", or "" if it has none


def headings(page: Page) -> Iterator[Heading]:
    """Yield the headings that belong to the page's outline, not those in callouts or code."""
    for line, state, number in LineWalker(page.text):
        match = _HEADING.match(line)
        if match and not state.hidden and state.callout_depth == 0:
            yield Heading(number, len(match[1]), match[2], match[3] or "")


def front_matter(page: Page) -> Iterator[tuple[int, str]]:
    """Yield (line number, line) for each line of the settings that open a page."""
    if page.lines and page.lines[0].strip() == "---":
        for number, line in enumerate(page.lines[1:], 2):
            if line.strip() == "---":
                return
            yield number, line
