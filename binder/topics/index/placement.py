"""An index entry does not share a line with a heading, a ``:::`` fence, or a footnote.

Bad::

    ## Memory wall\\index{Memory wall}

Good: the entry sits in the first paragraph that discusses the term.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_RULES = (
    ("index_on_heading", re.compile(r"^#{1,6}\s+.*\\index\{"),
     "\\index{} on same line as heading"),
    ("index_before_div", re.compile(r"\\index\{[^}]*\}:::"),
     "\\index{} directly before ::: (div/callout)"),
    ("index_after_div", re.compile(r"^::+\s+\{(?![^\n]*fig-cap=)[^}]*\}\s*\\index\{"),
     "\\index{} on same line as div/callout"),
    ("index_before_footnote", re.compile(r"^\\index\{[^}]*\}.*\[\^[^\]]+\]:"),
     "\\index{} before footnote definition"),
)


def find(page: Page) -> Iterator[Finding]:
    """Report each line that breaks one of the rules."""
    for number, line in lines_outside_code(page.lines):
        for code, pattern, message in _RULES:
            if pattern.search(line):
                yield Finding(number, code, message, context=line.strip()[:120])


CHECK = Check(
    group="index",
    name="placement",
    report_name="indexes",
    description="Check LaTeX \\index{} placement",
    find=find,
    note="\\index{} not inline with headings/callouts",
)
