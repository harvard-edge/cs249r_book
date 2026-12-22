"""``\\index{}`` parsing shared by the checks in this topic."""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.topics.check import Page

# Pages whose index entries are not checked: they repeat or define book-wide terms.
UNINDEXED_PAGES = (
    "/frontmatter/",
    "/backmatter/",
    "/parts/",
    "/glossary/",
    "/appendix",
    "_shelved",
    "/_build/",
)

INDEX_TAG = re.compile(r"\\index\{([^{}]*(?:\{[^{}]*\}[^{}]*)?)\}")
SEE_ENTRY = re.compile(r"^([^|]+)\|see(?:also)?\{([^}]+)\}$")


def tags(page: Page) -> Iterator[tuple[int, str]]:
    """Yield the line number and key of each ``\\index{key}`` on the page."""
    for match in INDEX_TAG.finditer(page.text):
        yield page.text.count("\n", 0, match.start()) + 1, match[1]


def headword(key: str) -> str:
    """Return the main entry as printed: ``Cache`` for ``cache@Cache!misses``."""
    main = key.split("!", 1)[0]
    return main.split("@", 1)[1] if "@" in main else main


def outside_code(lines: Sequence[str]) -> Iterator[tuple[int, str]]:
    """Yield the number and text of each line that is not in a fenced code block."""
    in_code = False
    for number, line in enumerate(lines, 1):
        if line.strip().startswith("```"):
            in_code = not in_code
        elif not in_code:
            yield number, line
