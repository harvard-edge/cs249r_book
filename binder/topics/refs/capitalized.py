"""A typed reference in mid-sentence is lowercase, as the MIT Press style asks.

Bad: "as Chapter 12 shows". Good: "as chapter 12 shows".
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.refs.markdown import around

_CAPITALIZED = re.compile(r"(?<=[a-z,;:] )(Chapter|Section|Figure|Table) \d")
_NOT_PROSE = ("#", "<!--", "-->", "|", ":::")
_ATTRIBUTES = ("fig-cap=", "fig-alt=", "title=")


def find(page: Page) -> Iterator[Finding]:
    """Report each capitalized noun and number inside a sentence."""
    for number, line in lines_outside_code(page.lines):
        if line.strip().startswith(_NOT_PROSE) or any(name in line for name in _ATTRIBUTES):
            continue
        for match in _CAPITALIZED.finditer(line):
            yield Finding(
                line=number,
                code="mitpress_capitalized_refs",
                message=f'Lowercase "{match[1].lower()}" in prose refs (§10.4)',
                context=around(line, match, 10, 10),
                severity="warning",
            )


CHECK = Check(
    group="refs",
    name="capitalized",
    report_name="mitpress-capitalized-refs",
    description='Lowercase "chapter/section/figure/table" in prose references (MIT Press §10.4)',
    find=find,
    note='"chapter 12" lowercase in prose (§10.3.2)',
)
