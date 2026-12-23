"""Name a record by what it holds, not "ledger".

Bad: ``Keep a scenario ledger.`` Good: ``Keep a list of scenarios.``

The word had spread to about 850 places before it was banned. The right word
depends on the sentence, so this check only reports it.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import COMMENT, INLINE_CODE, URL, blank, body_lines

_COINED = re.compile(r"\bledgers?\b", re.IGNORECASE)


def find(page: Page) -> Iterator[Finding]:
    """Report the word wherever it prints: headings, lists, tables, and captions included."""
    for number, line in body_lines(page.lines):
        for match in _COINED.finditer(blank(line, INLINE_CODE, URL, COMMENT)):
            yield Finding(
                number,
                "coined_noun",
                f"'{match[0]}' is a banned coined noun. Name the record plainly for what it "
                "holds: list, log, table, record, or account.",
                context=line.strip()[:140],
            )


CHECK = Check(
    group="prose",
    name="coined-nouns",
    report_name="coined-nouns",
    description="Records are named plainly, not 'ledger'",
    find=find,
    note='no "ledger": name the record plainly (list, log, table, record)',
)
