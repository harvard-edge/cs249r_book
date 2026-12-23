"""Tables use the percent sign.

Bad: ``| 86.4 percent |``. Good: ``| 86.4% |``. A heading such as "Percent of total"
is fine, and so is "percentage points", which is a different unit.
``binder format percent-tables`` makes this change.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import excerpt, table_rows

# A number, a range such as 3–4, or inline code, and then the word.
SPELLED_OUT = re.compile(
    r"(\d[\d.,]*(?:\s*[\-–—]\s*\d[\d.,]*)?|`[^`]*`)\s+percent\b", re.IGNORECASE
)


def find(page: Page) -> Iterator[Finding]:
    """Report "percent" after a number in a pipe table."""
    for i in table_rows(page.lines):
        for match in SPELLED_OUT.finditer(page.lines[i]):
            change = (match[0], f"{match[1]}%")
            yield Finding(
                line=i + 1,
                code="percent_in_table",
                message=(
                    "Use the % symbol, not the word 'percent', inside tables: "
                    f"'{change[0]}' → '{change[1]}'. Run "
                    "'./binder/binder format percent-tables' to auto-fix."
                ),
                context=excerpt(page.lines[i], *match.span(), before=5),
                suggestion=f"{change[0]} → {change[1]}",
            )


CHECK = Check(
    group="numbers",
    name="percent-in-tables",
    report_name="percent-in-tables",
    description="Tables use the % symbol, not the word 'percent' (prose keeps the word)",
    find=find,
    note="use % symbol inside tables, not the word 'percent'",
)
