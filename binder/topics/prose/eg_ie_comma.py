"""A comma follows "e.g." and "i.e."

Bad: ``(e.g. ImageNet)``. Good: ``(e.g., ImageNet)``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt

_NO_COMMA = re.compile(r"\b(?:e\.g|i\.e)\.\s+\w")


def find(page: Page) -> Iterator[Finding]:
    """Report each "e.g." or "i.e." that runs straight into a word."""
    for number, line in lines_outside_code(page.lines):
        if line.lstrip().startswith("#|"):
            continue
        for match in _NO_COMMA.finditer(line):
            yield Finding(
                number,
                "mitpress_eg_ie_comma",
                'Missing comma after e.g./i.e. — write "e.g.," or "i.e.," (§10.10)',
                context=excerpt(line, *match.span(), before=5, after=15),
                severity="warning",
            )


CHECK = Check(
    group="punctuation",
    name="eg-ie-comma",
    report_name="mitpress-eg-ie-comma",
    description="Comma after e.g. and i.e. (MIT Press §10.10)",
    find=find,
    note="comma after e.g./i.e. (§10.10)",
)
