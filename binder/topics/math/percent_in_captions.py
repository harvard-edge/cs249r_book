"""Captions spell out "percent".

Bad: ``fig-cap="Loads take 5% of the time"``. Good: ``fig-cap="Loads take 5 percent of the time"``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import excerpt

_CAPTION = re.compile(r'(?:fig-cap|tbl-cap)="([^"]*)"')
_SYMBOL = re.compile(r"\d\s*%")


def find(page: Page) -> Iterator[Finding]:
    """Report percent signs in ``fig-cap`` and ``tbl-cap`` attributes."""
    for number, line in enumerate(page.lines, 1):
        for caption in _CAPTION.finditer(line):
            for match in _SYMBOL.finditer(caption[1]):
                yield Finding(
                    line=number,
                    code="mitpress_percent_in_caption",
                    message='Use "percent" not "%" in fig-cap/tbl-cap prose (§10.2)',
                    context=excerpt(caption[1], *match.span()),
                    severity="warning",
                )


CHECK = Check(
    group="numbers",
    name="percent-in-captions",
    report_name="mitpress-percent-in-captions",
    description="No % in figure/table captions — spell out 'percent' (MIT Press §10.2)",
    find=find,
    note="spell out 'percent' in captions",
)
