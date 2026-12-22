"""The paragraph that opens a chapter starts with a word.

Its first letter is set as a drop cap, which fails on a cross-reference, a link,
or inline code. Bad: ``@fig-stack shows the layers.``
Good: ``The layers in @fig-stack depend on each other.``

Known gap: a closing fence of four or more colons counts as an opening one, so a
page with such a div before its first paragraph is not checked.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_CHAPTER = re.compile(r"^#\s+[^#].*\{#sec-")
_SECTION = re.compile(r"^##\s+[^#]")
_UNNUMBERED = re.compile(r"^##\s+.*\{.*\.unnumbered.*\}")
# Blank lines, comments, LaTeX commands, list items, and headings.
_NOT_A_PARAGRAPH = re.compile(r"^\s*(?:$|<!--|\\|[-*+#]|\d+\.)")
_RULES = (
    (re.compile(r"^\s*@(sec|fig|tbl|lst|eq|algo)-"), "dropcap_crossref", "cross-reference"),
    (re.compile(r"^\s*\["), "dropcap_link", "markdown link"),
    (re.compile(r"^\s*`"), "dropcap_inline", "inline code"),
)


def find(page: Page) -> Iterator[Finding]:
    """Report the opening paragraph when it starts with anything but text."""
    in_chapter = in_section = False
    for number, line in _body(page):
        if _CHAPTER.match(line):
            in_chapter, in_section = True, False
        elif in_chapter and _SECTION.match(line) and not _UNNUMBERED.match(line):
            in_section = True
        elif in_section and not _NOT_A_PARAGRAPH.match(line):
            for pattern, code, start in _RULES:
                if pattern.match(line):
                    message = f"Drop cap paragraph starts with {start}"
                    yield Finding(number, code, message, context=line.strip()[:120])
            return


def _body(page: Page) -> Iterator[tuple[int, str]]:
    """Yield the lines outside front matter, code blocks, and divs."""
    in_front_matter = re.match(r"---\s*$", page.lines[0]) is not None if page.lines else False
    in_code = False
    depth = 0
    for number, line in enumerate(page.lines, 1):
        if in_front_matter:
            in_front_matter = number == 1 or not re.match(r"---\s*$", line)
        elif line.startswith("```"):
            in_code = not in_code
        elif in_code:
            continue
        elif line.startswith(":::"):
            depth = max(0, depth - 1) if line.strip() == ":::" else depth + 1
        elif depth == 0:
            yield number, line


CHECK = Check(
    group="markup",
    name="dropcaps",
    report_name="dropcaps",
    description="Validate drop cap compatibility",
    find=find,
)
