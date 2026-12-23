"""The text after a bold lead-in and colon starts with a capital letter.

Bad: ``**Latency**: the time ...``. Good: ``**Latency**: The time ...``.
This follows CMOS §6.63. It applies to footnotes, list items, and paragraphs.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_LEAD_IN = re.compile(
    r"^(?:[-*1-9.]+\s+|\s*\[\^fn-[^\]]+\]:\s*|\s*(?:\[offset=[^\]]+\]\s*)?)"
    r"\*\*([^*]+)\*\*(?:\\index\{[^}]+\})*:\s*([a-z])"
)


def find(page: Page) -> Iterator[Finding]:
    """Report each lowercase lead-in outside code blocks and headings."""
    in_code = False
    for number, line in enumerate(page.lines, 1):
        text = line.strip()
        if text.startswith("```"):
            in_code = not in_code
            continue
        match = _LEAD_IN.match(text)
        if in_code or not match:
            continue
        yield Finding(
            line=number,
            code="bold_leadin_colon_capitalization",
            message=(
                "CMOS §6.63 / §14.19 violation: First letter after lead-in colon "
                f"'{match[1]}: {match[2]}' must be capitalized when introducing "
                "a complete sentence definition."
            ),
            context=text[:100],
        )


CHECK = Check(
    group="footnotes",
    name="lead-in-capitalization",
    report_name="footnote-lead-in-capitalization",
    description="Enforce CMOS §6.63 / §14.19 bold lead-in colon capitalization",
    find=find,
    note="CMOS §6.63 / §14.19 bold lead-in colon capitalization",
)
