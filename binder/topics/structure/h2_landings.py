"""A section says something before its first subsection.

Bad: ``### Bandwidth`` directly under ``## Memory``. Good: a paragraph between them that
tells the reader what the section is for.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.structure.markdown import headings

_INDEX_ENTRIES = re.compile(r"(?:\\index\{[^}]*\}\s*)+")  # they print nothing


def find(page: Page) -> Iterator[Finding]:
    """Report ``##`` headings with only index entries and comments before a ``###``."""
    outline = list(headings(page))
    for section, below in zip(outline, outline[1:]):
        if section.level != 2 or below.level != 3:
            continue
        between = page.lines[section.line : below.line - 1]
        if not any(_prints(line.strip()) for line in between):
            yield Finding(
                line=section.line,
                code="h2_missing_landing",
                message=(
                    f"Section '{section.text}' needs orientation prose before "
                    f"subsection '{below.text}'"
                ),
                context=f"{section.text[:60]} → {below.text[:60]}",
            )


def _prints(line: str) -> bool:
    return bool(line) and not line.startswith("<!--") and bool(_INDEX_ENTRIES.sub("", line))


CHECK = Check(
    group="structure",
    name="h2-landings",
    report_name="h2-landings",
    description="Sections have prose before their first subsection",
    find=find,
    note="a section has prose before its first subsection",
)
