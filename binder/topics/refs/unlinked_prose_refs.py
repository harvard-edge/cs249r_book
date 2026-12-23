"""Prose points to sections with cross-references, not typed numbers.

Bad: "Appendix B" or "Section 3.1", which go wrong when a chapter moves.
Good: ``@sec-appendix-units``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_TYPED_REFERENCE = re.compile(r"\b(?:Appendix|Section|Chapter)\s+(?:[A-Z]\b|\d+(?:\.\d+)*)")
_NOT_PROSE = ("#|", ":::", "|", "<!--")
_EXEMPT_BEFORE = ("`", "\\index", "\\ref", "fig-cap", "fig-alt")
_EXEMPT_LINES = ("Chapter Reference", "Section References")


def find(page: Page) -> Iterator[Finding]:
    """Report each typed appendix, section, or chapter number."""
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        if text.startswith(_NOT_PROSE) or any(phrase in text for phrase in _EXEMPT_LINES):
            continue
        for match in _TYPED_REFERENCE.finditer(line):
            if not any(mark in line[: match.start()] for mark in _EXEMPT_BEFORE):
                yield Finding(
                    line=number,
                    code="unlinked_prose_ref",
                    message=(
                        f"Unlinked hardcoded reference '{match[0]}' in prose "
                        "-- use @sec- cross-references instead of plain text"
                    ),
                    context=text[:100],
                )


CHECK = Check(
    group="refs",
    name="unlinked-prose-refs",
    report_name="unlinked-prose-refs",
    description="Flag unlinked hardcoded prose references like 'Appendix B' or 'Section 3.1'",
    find=find,
    note="hardcoded Appendix A / Section 3.1 / Chapter 2 in prose must use @sec-",
)
