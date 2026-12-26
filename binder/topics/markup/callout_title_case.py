"""A callout title is in sentence case.

Bad: ``title="Why Bandwidth Binds First"``.
Good: ``title="Why bandwidth binds first"``.

Names and acronyms that keep their capitals are in ``rules/heading_rules.yaml``.
"""

from __future__ import annotations

from typing import Iterator

from binder.cli.core.heading_case import (
    is_exempt_callout_title,
    transform_sentence_case,
)
from binder.topics.check import Check, Finding, Page
from binder.topics.markup.markdown import TITLE


def find(page: Page) -> Iterator[Finding]:
    """Report each title that sentence case would change."""
    for number, line in enumerate(page.lines, 1):
        text = line.strip()
        match = TITLE.search(text) if text.startswith(":::") else None
        title = match[1].strip() if match else ""
        if not title or is_exempt_callout_title(title):
            continue
        expected = transform_sentence_case(title, is_callout=True)
        if title != expected:
            yield Finding(
                number,
                "callout-title-case",
                f"expected '{expected}', got '{title}'",
                context=text[:100],
            )


CHECK = Check(
    group="markup",
    name="callout-title-case",
    report_name="callout-title-case",
    description="Callout title attribute sentence-case compliance",
    find=find,
    note="callout title attribute sentence-case compliance",
    rule_file=("heading_rules.yaml", "terms.yaml"),
)
