"""Body text spells out "percent".

Bad: "uses 98.5% of memory". Good: "uses 98.5 percent of memory". Write a range as
"30 to 50 percent". Tables, math, code, and quotations keep the sign; captions
belong to ``percent-in-captions``.
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import CAPTION_ATTRIBUTES, excerpt, table_rows

_SYMBOL = re.compile(r"\d[\d.,]*\s*%")
_RANGE_START = re.compile(r"\d[\d.,]*\s*[–—-]\s*$")

# Removed in this order: code and math may contain braces and quotation marks.
_NOT_PROSE = (
    (re.compile(r"`[^`]*`"), ""),
    (re.compile(r"\$\$?[^$]*\$\$?"), ""),
    (re.compile(r"\{[^}]*\}"), ""),  # attributes, such as {width=100%}
    (re.compile(r"\]\([^)]*\)"), "]()"),  # link targets, such as a%20b
    (re.compile(r"<[^>]*>"), ""),
    (re.compile(r'"[^"]*"|“[^”]*”'), ""),  # quotations stay as written
)


def find(page: Page) -> Iterator[Finding]:
    """Report percent signs after a number in body text."""
    rows = {i + 1 for i in table_rows(page.lines)}
    for number, line in lines_outside_code(_without_comments_and_styles(page.lines)):
        if number in rows or line.strip().startswith(("#|", ":")):
            continue
        if any(attribute in line for attribute in CAPTION_ATTRIBUTES):
            continue
        for pattern, replacement in _NOT_PROSE:
            line = pattern.sub(replacement, line)
        for match in _SYMBOL.finditer(line):
            if _RANGE_START.search(line[: match.start()]):
                fix = "(range) X to Y percent"
                message = (
                    f"Spell out 'percent' in body prose: '{match[0]}' is part of a range — "
                    "rewrite the whole range as 'X to Y percent' (e.g. '30 to 50 percent')."
                )
            else:
                fix = f"{match[0].rstrip('%').strip()} percent"
                message = (
                    "Spell out 'percent' in body prose, not the % symbol: "
                    f"'{match[0]}' → '{fix}'. (% stays in tables, equations, code, and figures.)"
                )
            yield Finding(
                line=number,
                code="percent_in_prose",
                message=message,
                context=excerpt(line, *match.span(), before=25, after=8),
                suggestion=f"{match[0]} → {fix}",
            )


def _without_comments_and_styles(lines: Sequence[str]) -> Iterator[str]:
    """Yield the lines, with those of multi-line comments and style blocks left empty."""
    end = ""
    for line in lines:
        text = line.strip().lower()
        if end:
            end = "" if end in text else end
            yield ""
        elif text.startswith("<!--") and "-->" not in text:
            end = "-->"
            yield ""
        elif "<style" in text and "</style>" not in text:
            end = "</style>"
            yield ""
        else:
            yield line


CHECK = Check(
    group="numbers",
    name="percent-in-prose",
    report_name="percent-in-prose",
    description="Body prose spells out 'percent'; % only in tables/equations/code/figures",
    find=find,
    note="spell out 'percent' in body prose, not the % symbol",
)
