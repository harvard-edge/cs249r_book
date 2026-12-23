"""A ``:::`` fence has attributes in braces or nothing after it.

Bad: ``::: callout-tip``. Good: ``::: {.callout-tip}``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_TRAILING_TEXT = re.compile(r"^(:{3,}) +[^{ ]")
_OUTER = (
    "malformed_div_fence_4",
    "Nested div fence (::::) has trailing text; must be bare :::: or :::: {.class}",
)
_INNER = (
    "malformed_div_fence_3",
    "Div fence (:::) has trailing text; must be bare ::: or ::: {.class}",
)


def find(page: Page) -> Iterator[Finding]:
    """Report each fence followed by plain text."""
    for number, line in lines_outside_code(page.lines):
        match = _TRAILING_TEXT.match(line.strip())
        if match:
            code, message = _INNER if match[1] == ":::" else _OUTER
            yield Finding(number, code, message, context=line.strip()[:80])


CHECK = Check(
    group="markup",
    name="div-fences",
    report_name="div-fences",
    description="Malformed div fences (::: / ::::) with trailing text",
    find=find,
    note=":::/ :::: balance and form",
)
