"""Find the war stories in a chapter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from binder.cli.core.callout_blocks import numbered_prefixes
from binder.cli.core.citations import NON_CITATION_PREFIXES
from binder.topics.check import Page

# The chapters call these boxes war stories; ``case-study`` is the older class name.
_STORY = re.compile(r"\.callout-(?:war-story|case-study)\b")
_TITLE = re.compile(r'title="([^"]*)"')


def _not_a_source_prefixes() -> tuple[str, ...]:
    return NON_CITATION_PREFIXES + tuple(f"{p}-" for p in numbered_prefixes())


@dataclass(frozen=True)
class Story:
    """A war story: a box that tells what happened in a real failure."""

    line: int
    title: str
    body: str

    @property
    def sources(self) -> list[str]:
        """The keys it cites, sorted, without references to figures and sections."""
        keys = set(re.findall(r"@([A-Za-z][\w:+.-]*[A-Za-z0-9])", self.body))
        skip = _not_a_source_prefixes()
        return sorted(key for key in keys if not key.lower().startswith(skip))


def stories(page: Page) -> Iterator[Story]:
    """Yield each war story on a page."""
    for index, line in enumerate(page.lines):
        if _STORY.search(line):
            title = _TITLE.search(line)
            body = "\n".join(_box(page.lines[index:]))
            yield Story(index + 1, title[1] if title else "(untitled)", body)


def _box(lines: list[str]) -> Iterator[str]:
    """Yield the lines of the box that opens on the first line, including boxes inside it."""
    depth = 0
    for line in lines:
        yield line
        if re.match(r"\s*:::+\s*\{", line):
            depth += 1
        elif re.fullmatch(r"\s*:::+\s*", line):
            depth -= 1
            if depth == 0:
                return
