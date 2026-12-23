"""Periods and commas go inside quotation marks.

Bad: ``the "memory wall".`` Good: ``the "memory wall."``
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import blank, excerpt, outside_comments

_OUTSIDE = re.compile(r"(\w+)([\"”])([,.])")
_NOT_PROSE = (
    re.compile(r"`[^`]*`"),
    re.compile(r"\$\$?[^$]+\$\$?"),
    re.compile(r"\{[^{}]*\}"),
    re.compile(r"\]\([^)]+\)"),
)


def find(page: Page) -> Iterator[Finding]:
    """Report each period or comma that follows a closing quotation mark."""
    for number, line in outside_comments(lines_outside_code(page.lines)):
        if line.lstrip().startswith("#"):
            continue
        for match in _OUTSIDE.finditer(blank(line, *_NOT_PROSE)):
            word, quote, mark = match.groups()
            yield Finding(
                number,
                "quote_punctuation_placement",
                f"Period or comma placed outside quotation marks ('{quote}{mark}'); move "
                f"punctuation inside quotes (e.g. '{mark}{quote}') per CMOS §6.9 / MIT Press §10",
                context=excerpt(line, *match.span(), after=15),
                suggestion=f"{word}{mark}{quote}",
                severity="warning",
            )


CHECK = Check(
    group="punctuation",
    name="quotes",
    report_name="mitpress-quote-punctuation",
    description="Periods and commas inside quotation marks (CMOS §6.9 / MIT Press §10)",
    find=find,
    note='periods and commas inside quotation marks per CMOS §6.9 (," and .")',
)
