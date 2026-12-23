"""Prose uses decimal units.

Bad: ``512 GiB of DRAM``. Good: ``512 GB of DRAM``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import excerpt, text_with_units

_BINARY_UNIT = re.compile(r"\b(?:GiB|TiB|MiB|KiB)\b")


def find(page: Page) -> Iterator[Finding]:
    """Report binary units outside tables, math, and code."""
    for number, prose, line in text_with_units(page):
        for match in _BINARY_UNIT.finditer(prose):
            yield Finding(
                line=number,
                code="binary_units",
                message="Use GB/TB not GiB/TiB in prose (book-prose.md)",
                context=excerpt(line, *match.span(), before=3, after=3),
                suggestion=f"{match[0]} → {match[0].replace('i', '')}",
                severity="warning",
            )


CHECK = Check(
    group="numbers",
    name="binary-units",
    report_name="binary-units",
    description="No GiB/TiB in prose — use GB/TB",
    find=find,
    note="GB/TB not GiB/TiB",
)
