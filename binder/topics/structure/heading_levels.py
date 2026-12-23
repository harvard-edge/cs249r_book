"""Headings go one level deeper at a time.

Bad: ``## Memory`` and then ``#### Caches``. Good: ``## Memory`` and then ``### Caches``.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.structure.markdown import headings


def find(page: Page) -> Iterator[Finding]:
    """Report headings that skip a level."""
    above = 0
    for heading in headings(page):
        if above and heading.level > above + 1:
            skipped = ", ".join(f"H{level}" for level in range(above + 1, heading.level))
            yield Finding(
                line=heading.line,
                code="heading_level_skip",
                message=f"Heading jumps from H{above} to H{heading.level} (skips {skipped})",
                context=heading.text,
                severity="warning",
            )
        above = heading.level


CHECK = Check(
    group="structure",
    name="heading-levels",
    report_name="heading-levels",
    description="Headings do not skip levels",
    find=find,
    note="headings go one level deeper at a time",
)
