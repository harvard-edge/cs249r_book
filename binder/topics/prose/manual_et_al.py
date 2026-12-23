"""Cite a paper with ``@key`` instead of typing its authors.

Bad: ``Smith et al. measured this.`` No reader can trace it to the bibliography.

Good: ``@smith2020 measured this.`` prints as "Smith et al. (2020) measured this."
Naming the authors beside ``[-@smith2020]``, which prints only the year, is also fine.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import paragraph_lines

_ET_AL = re.compile(r"\b([A-Z][A-Za-z\u00C0-\u017F'’-]+)\s+et\s+al\.")
_YEAR_ONLY = re.compile(r"\[-@[\w:.-]+\]")


def find(page: Page) -> Iterator[Finding]:
    """Report each typed "Name et al." with no year-only citation close after it."""
    for number, prose, line in paragraph_lines(page):
        for match in _ET_AL.finditer(prose):
            if not _YEAR_ONLY.search(prose[match.end() : match.end() + 60]):
                yield Finding(
                    number,
                    "manual_et_al",
                    f"Hand-typed '{match[0]}'. Use the narrative form `@key` instead — citeproc "
                    f"renders it as '{match[1]} et al. (year)' and keeps the claim traceable to "
                    "the bibliography.",
                    context=line.strip()[:140],
                )


CHECK = Check(
    group="prose",
    name="manual-et-al",
    report_name="manual-et-al",
    description="Authors are cited with @key, not typed",
    find=find,
    note="hand-typed 'Author et al.' — use narrative @key",
)
