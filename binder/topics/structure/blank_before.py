"""A heading or ``:::`` box has a blank line before it.

Without one, Pandoc reads the line as part of the paragraph above. Its label is lost, and
every reference to it prints as "?@sec-memory". In 2026 this broke 664 references in one PDF.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_HEADING = re.compile(r"#{1,6} \S")
_BOX = re.compile(r":{3,} ?\{")


def find(page: Page) -> Iterator[Finding]:
    """Report headings and boxes directly under a line of text."""
    for number, line in lines_outside_code(page.lines):
        before = page.lines[number - 2] if number > 1 else ""
        # Front matter, a box, a comment, and code may all touch what follows them.
        if not before.strip() or before.startswith(("---", ":::", "<!--")):
            continue
        is_box = bool(_BOX.match(line)) and not before.startswith("```")
        if _HEADING.match(line) or is_box:
            what = "box" if is_box else "heading"
            yield Finding(
                line=number,
                code="heading-blank-before",
                message=f"{what} has no blank line before it, so Pandoc joins it to the paragraph",
                context=line[:120],
                suggestion="Add a blank line above it.",
            )


CHECK = Check(
    group="headers",
    name="blank-before",
    report_name="heading-blank-before",
    description="Headings and boxes have a blank line before them",
    find=find,
    note="a heading or ::: box needs a blank line before it, or its label is lost",
)
