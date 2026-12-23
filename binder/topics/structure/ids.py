"""Every heading has a label, so that other pages can refer to it.

Bad: ``## Memory``. Good: ``## Memory {#sec-memory}``.

Opt-in: ``binder fix headers add`` writes the missing labels.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.structure.markdown import headings


def find(page: Page) -> Iterator[Finding]:
    """Report numbered headings without a ``#sec-`` label."""
    for heading in headings(page):
        if ".unnumbered" not in heading.attributes and "{#sec-" not in heading.attributes:
            yield Finding(
                line=heading.line,
                code="missing_section_id",
                message=f"Header missing section ID: {heading.text}",
                context=page.lines[heading.line - 1].strip()[:160],
            )


CHECK = Check(
    group="headers",
    name="ids",
    report_name="headers",
    description="Numbered headings have {#sec-...} labels",
    find=find,
    note="numbered headings have {#sec-...} labels",
    default=False,
)
