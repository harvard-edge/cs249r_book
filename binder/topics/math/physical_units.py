"""Energy per operation is in picojoules, written ``pJ``.

Bad: ``5 PJ/bit``, which is petajoules, 10^27 times larger. Good: ``5 pJ/bit``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_PETAJOULES = re.compile(r"\bPJ/(?:bit|MAC|op|cycle)\b")


def find(page: Page) -> Iterator[Finding]:
    """Report the first petajoule rate on each line, anywhere on the page."""
    for number, line in enumerate(page.lines, 1):
        match = _PETAJOULES.search(line)
        if match:
            yield Finding(
                line=number,
                code="physical_unit_capitalization_error",
                message=(
                    f"Physical unit mismatch '{match[0]}': 'PJ' is Petajoules (10^15 J). "
                    "Use 'pJ' for picojoules (10^-12 J)."
                ),
                context=line.strip()[:100],
            )


CHECK = Check(
    group="footnotes",
    name="physical-units",
    report_name="footnote-physical-units",
    description="Check SI physical unit capitalization (e.g. pJ/bit vs PJ/bit)",
    find=find,
    note="physical unit capitalization (e.g. pJ/bit vs PJ/bit)",
)
