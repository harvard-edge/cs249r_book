r"""A space follows a times sign that comes before a word.

Bad: ``5$\times$faster``. Good: ``5$\times$ faster``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import excerpt

_GLUED = re.compile(r"\$\\times\s*\$(?=[a-zA-Z\(])")


def find(page: Page) -> Iterator[Finding]:
    """Report times signs that touch the next word or parenthesis."""
    for number, line in lines_outside_code(page.lines):
        for match in _GLUED.finditer(line):
            yield Finding(
                line=number,
                code="times_spacing",
                message="Add space after $\\times$ before word or unit (e.g. $\\times$ speedup)",
                context=excerpt(line, *match.span(), before=2),
                severity="warning",
            )


CHECK = Check(
    group="math",
    name="times-spacing",
    report_name="times-spacing",
    description="Space after $\\times$ before word/unit (book-prose.md)",
    find=find,
    note="space after $\\times$",
)
