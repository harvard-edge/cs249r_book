"""Digits come before "percent", because it is a unit.

Bad: "five percent". Good: "5 percent".
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import excerpt

_NUMBER_WORD = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty(?:-(?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"(?:thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:-\w+)?|one hundred)\s+percent\b",
    re.IGNORECASE,
)


def find(page: Page) -> Iterator[Finding]:
    """Report spelled-out numbers up to one hundred before "percent"."""
    for number, line in lines_outside_code(page.lines):
        for match in _NUMBER_WORD.finditer(line):
            yield Finding(
                line=number,
                code="percent_word_before",
                message=(
                    "Use digit before 'percent', not spelled-out word: "
                    f"'{match[0]}' → replace with digit form"
                ),
                context=excerpt(line, *match.span(), after=20),
                severity="warning",
            )


CHECK = Check(
    group="numbers",
    name="percent-word-before",
    report_name="percent-word-before",
    description="Digits required before 'percent' (percent acts as a unit)",
    find=find,
    note="digits before 'percent', not spelled-out words (5 percent not five percent)",
)
