"""Use English in a sentence, and Latin abbreviations only in parentheses.

Bad: ``Vision datasets, e.g., ImageNet, are large.``

Good: ``Vision datasets, for example ImageNet, are large.`` or
``Vision datasets (e.g., ImageNet) are large.``

Headings and tables may use the abbreviations, because space is short.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.protected_contexts import (
    LineWalker,
    heading_level,
    inline_protected_spans,
    is_div_attribute_line,
    is_python_chunk_option,
    is_table_row,
    position_in_spans,
)
from binder.topics.check import Check, Finding, Page

_ENGLISH = {"e.g.": "for example", "i.e.": "that is", "etc.": "and so on"}
_LATIN = re.compile(r"(?<![\w.])(?:e\.g\.|i\.e\.|etc\.)(?!\w)")


def find(page: Page) -> Iterator[Finding]:
    """Report each Latin abbreviation outside parentheses."""
    for line, state, number in LineWalker(page.text):
        if (
            state.hidden
            or is_python_chunk_option(line)
            or is_div_attribute_line(line)
            or heading_level(line) is not None
            or is_table_row(line)
        ):
            continue
        markup = inline_protected_spans(line)
        allowed = markup + _parentheses(line, markup)
        for match in _LATIN.finditer(line):
            if not position_in_spans(match.start(), allowed):
                latin, english = match[0], _ENGLISH[match[0]]
                yield Finding(
                    number,
                    "latin-running-text",
                    f"{latin!r} in running text — prefer {english!r}",
                    context=line[:160],
                    suggestion=f"Replace {latin!r} with {english!r} (e.g. in running text) "
                    "or enclose in parentheses",
                    severity="warning",
                )


def _parentheses(line: str, markup: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the range of each ``(...)``, ignoring those in markup such as ``$[0, 1)$``."""
    spans, opened = [], []
    for match in re.finditer(r"[()]", line):
        if position_in_spans(match.start(), markup):
            continue
        if match[0] == "(":
            opened.append(match.start())
        elif opened:
            spans.append((opened.pop(), match.end()))
    return spans


CHECK = Check(
    group="prose",
    name="latin-abbrevs",
    report_name="latin-abbrevs",
    description="English over Latin in running text (§10.6)",
    find=find,
    note="viz./e.g./etc. in running text (§10.6)",
)
