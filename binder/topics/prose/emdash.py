"""An em dash has no spaces around it.

Bad: ``one machine — or many``. Good: ``one machine—or many``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt

_SPACED = re.compile(r"\S — \S")
# Dashes that mark an empty table cell, and attributes such as captions.
_EXEMPT = ("| —", "— |", "fig-cap=", "fig-alt=", "title=")


def find(page: Page) -> Iterator[Finding]:
    """Report each em dash between spaces, outside chapter titles and attributes."""
    for number, line in lines_outside_code(page.lines):
        if line.lstrip().startswith(("#|", "# ")) or any(text in line for text in _EXEMPT):
            continue
        for match in _SPACED.finditer(line):
            yield Finding(
                number,
                "mitpress_spaced_emdash",
                "Close up em dash: word—word not word — word (§1)",
                context=excerpt(line, *match.span(), before=5, after=15),
                severity="warning",
            )


CHECK = Check(
    group="punctuation",
    name="emdash",
    report_name="mitpress-spaced-emdash",
    description="No spaced em dashes in prose — use word—word (MIT Press §1)",
    find=find,
    note="word—word, no spaces",
    default=False,
)
