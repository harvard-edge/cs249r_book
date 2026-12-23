"""Headings below the section level are in sentence case.

Bad: ``### The Memory Wall In Practice``. Good: ``### The memory wall in practice``.

MIT Press style, section 10.3.1. Names and acronyms that keep their capitals are in
``heading_rules.yaml``. ``binder headings apply`` applies the same rule.
"""

from __future__ import annotations

from typing import Iterator

from binder.cli.core.heading_case import heading_changes
from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report ``###`` and deeper headings that are not in sentence case."""
    for number, current, expected in heading_changes(page.text):
        yield Finding(
            line=number,
            code="heading-case",
            message=f"expected: {expected.strip()}",
            context=current.strip(),
        )


CHECK = Check(
    group="headers",
    name="case",
    report_name="heading-case",
    description="Headings below the section level are in sentence case",
    find=find,
    note="### and deeper headings are in sentence case (MIT Press 10.3.1)",
    rule_file="heading_rules.yaml",
)
