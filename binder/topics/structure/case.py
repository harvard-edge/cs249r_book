"""Headings follow MIT Press §10.3.1 case: H1/H2 headline style, H3+ sentence case.

Bad: ``## The memory wall``, ``### The Memory Wall In Practice``, ``### Using pytorch``.
Good: ``## The Memory Wall``, ``### The memory wall in practice``, ``### Using PyTorch``.

Names and acronyms come from ``terms.yaml`` and structural exemptions from
``heading_rules.yaml``. ``binder headings apply`` applies the same rule.
"""

from __future__ import annotations

from typing import Iterator

from binder.cli.core.heading_case import heading_changes
from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report H1/H2 headings not in headline style and H3+ headings not in sentence case."""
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
    description="H1/H2 headings use headline style and H3+ headings use sentence case",
    find=find,
    note="H1/H2 headline style and H3+ sentence case (MIT Press 10.3.1)",
    rule_file=("heading_rules.yaml", "terms.yaml"),
)
