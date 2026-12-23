"""A range of numbers has an en dash.

Bad: ``100-200 watts``. Good: ``100–200 watts``.

Only ranges that rise, between numbers of two or more digits, are checked.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt

_HYPHEN = re.compile(r"(?<!CVE-)\b(\d{2,})-(\d{2,})")
_EXEMPT = ("$", "http", "{#", "@")  # lines with math, links, labels, or citations


def find(page: Page) -> Iterator[Finding]:
    """Report each hyphen between two numbers, on lines of plain prose."""
    for number, line in lines_outside_code(page.lines):
        if line.lstrip().startswith(("#|", "|")) or any(text in line for text in _EXEMPT):
            continue
        for match in _HYPHEN.finditer(line):
            low, high = match.groups()
            if 10 <= int(low) < int(high):
                yield Finding(
                    number,
                    "mitpress_hyphen_range",
                    f"Use en dash for ranges: {low}–{high} not {match[0]} (§2)",
                    context=excerpt(line, *match.span()),
                    suggestion=f"Use en-dash for number range: '{low}--{high}'",
                    severity="warning",
                )


CHECK = Check(
    group="punctuation",
    name="hyphen-range",
    report_name="mitpress-hyphen-range",
    description="En dash for number ranges (100–200 not 100-200, MIT Press §2)",
    find=find,
    note="en-dash for number ranges (§6.78)",
)
