"""No noun before a cross-reference, which prints its own.

Bad: "as Figure @fig-x shows", which prints "Figure figure 3.1". Good: "as @fig-x shows".

``[-@fig-x]`` prints only the number, so a noun before it is right.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_NOUN = (
    r"(?<![A-Za-z0-9_])(?:\*\*|\*|_)?"
    r"(sections?|secs?\.|§|chapters?|chaps?\.|chs?\.|appendi(?:x|ces)|apps?\."
    r"|tables?|tbls?\.|tabs?\.|figures?|figs?\.?|equations?|eqns?\.|eqs?\."
    r"|listings?|lsts?\.|algorithms?|algos?\.?|algs?\.)"
    r"(?:\*\*|\*|_)?"
)
_SPACE = r"[ \t~\u00A0\u202F]"
# "[@smith2020]" is an ordinary citation, so in brackets only a cross-reference counts.
_REFERENCE = r"(?:@([A-Za-z0-9_-]+)|\[(?!-)@((?:fig|tbl|sec|eq|lst|algo?)[-_][A-Za-z0-9_-]+)\])"
_NOUN_AND_REFERENCE = re.compile(rf"{_NOUN}(?:{_SPACE}|&nbsp;)+{_REFERENCE}", re.IGNORECASE)
_NOUN_AT_END = re.compile(rf"{_NOUN}{_SPACE}*$", re.IGNORECASE)
_REFERENCE_AT_START = re.compile(rf"\s*{_REFERENCE}", re.IGNORECASE)


def find(page: Page) -> Iterator[Finding]:
    """Report each noun before a reference, on the same line or across a line break."""
    previous, noun_at_end = 0, None
    for number, line in lines_outside_code(page.lines):
        if line.strip().startswith("#|"):
            continue
        if noun_at_end and previous == number - 1:
            if reference := _REFERENCE_AT_START.match(line):
                target = reference[1] or reference[2]
                context = page.lines[previous - 1].strip()[-60:]
                yield _finding(previous, noun_at_end[1], target, context)
        for match in _NOUN_AND_REFERENCE.finditer(line):
            yield _finding(number, match[1], match[2] or match[3], line.strip()[:100])
        previous, noun_at_end = number, _NOUN_AT_END.search(line)


def _finding(line: int, noun: str, target: str, context: str) -> Finding:
    """Report one noun and the reference it repeats."""
    return Finding(
        line=line,
        code="redundant_xref_prefix",
        message=(
            f"Redundant noun '{noun}' before native cross-reference '@{target}'. "
            f"Quarto prints the noun; write '@{target}' alone."
        ),
        context=context,
        suggestion=(
            f"Remove '{noun}' and use '@{target}' (or '@{target.capitalize()}' at sentence start)"
        ),
    )


CHECK = Check(
    group="refs",
    name="redundant-xref-prefix",
    report_name="redundant-xref-prefix",
    description="Flag redundant nouns before @-crossrefs",
    find=find,
    note="no redundant section/chapter/table/figure nouns before @-crossrefs",
)
