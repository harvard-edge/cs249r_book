"""The abbreviation of "versus" has a period.

Bad: ``training vs inference``. Good: ``training vs. inference``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.protected_contexts import LineWalker
from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt

_NO_PERIOD = re.compile(r"(?<= )vs(?=[ ,;:)\]])")
# Lines with labels, captions, links, code, or table cells.
_EXEMPT = (
    "{#", "@sec-", "@fig-", "@tbl-", "fig-cap=", "fig-alt=", "title=", "http", "-vs-",
    "\\index{", "`{python}", "| ",
)  # fmt: skip


def find(page: Page) -> Iterator[Finding]:
    """Report each "vs" with no period, on lines of plain prose.

    Comments are not prose. A contract block, for one, copies concept names as they are.
    """
    comments = {n for _, state, n in LineWalker(page.text) if state.in_html_comment}
    for number, line in lines_outside_code(page.lines):
        if number in comments:
            continue
        if line.lstrip().startswith("#") or any(text in line for text in _EXEMPT):
            continue
        for match in _NO_PERIOD.finditer(line):
            yield Finding(
                number,
                "mitpress_vs_period",
                'Use "vs." with period, not bare "vs" (§10.5)',
                context=excerpt(line, *match.span()),
                severity="warning",
            )


CHECK = Check(
    group="punctuation",
    name="vs-period",
    report_name="mitpress-vs-period",
    description='Use "vs." not bare "vs" (MIT Press §10.5)',
    find=find,
    note="vs. not vs (§10.5)",
)
