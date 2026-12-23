"""A cross-reference is capitalized at the start of a sentence and nowhere else.

``@Fig-x`` prints "Figure 3.1" and ``@fig-x`` prints "figure 3.1".

Bad: "@fig-x shows" and "as @Fig-x shows". Good: "@Fig-x shows" and "as @fig-x shows".

An algorithm is cited directly, as ``@algo-x``, not as "Algorithm @algo-x".
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.refs.markdown import Position, sentence_position

_REFERENCE = re.compile(r"@([Ff]ig|[Tt]bl|[Ss]ec|[Ee]q|[Ll]st|[Aa]lgo?)-[\w-]+")
_BRACKETED_ALGORITHM = re.compile(r"\[[Aa]lgorithm\s+@[Aa](lgo?-[\w-]+)\]")
_ALGORITHM = re.compile(r"(?<!\[)\b[Aa]lgorithm\s+@[Aa]lgo?-[\w-]+")
_FOOTNOTE = re.compile(r"^\s*\[\^fn-")


def find(page: Page) -> Iterator[Finding]:
    """Report each reference whose capital does not fit, and each doubled "Algorithm"."""
    for number, line in lines_outside_code(page.lines):
        if line.strip().startswith(("#|", ":::", "<!--")) or _FOOTNOTE.match(line):
            continue
        yield from _wrong_case(page, number, line)
        yield from _named_algorithms(page, number, line)


def _wrong_case(page: Page, number: int, line: str) -> Iterator[Finding]:
    """Report references with a missing or an extra capital."""
    for match in _REFERENCE.finditer(line):
        prefix = match[1]
        position = sentence_position(page.lines, number, match.start(), match.end())
        if prefix.islower() and position is Position.START:
            code = "xref_sentence_start_case"
            message = (
                f"Lowercase @{prefix}- at sentence start "
                f"-- use @{prefix.capitalize()}- for uppercase prefix"
            )
        elif (
            not prefix.islower()
            and position is Position.MIDDLE
            and not line.strip().startswith("#")
        ):
            code = "xref_midsentence_case"
            message = (
                f"Capitalized @{prefix}- mid-sentence "
                f"-- use @{prefix.lower()}- for lowercase prefix"
            )
        else:
            continue
        yield Finding(number, code, message, line.strip()[:100])


def _named_algorithms(page: Page, number: int, line: str) -> Iterator[Finding]:
    """Report references that repeat the word "Algorithm"."""
    for match in _BRACKETED_ALGORITHM.finditer(line):
        position = sentence_position(page.lines, number, match.start(), match.end())
        reference = f"@{'A' if position is Position.START else 'a'}{match[1]}"
        yield Finding(
            line=number,
            code="algorithm_ref_bracketed_prefix",
            message=(
                f"Use direct algorithm references such as {reference}, "
                "not bracketed [Algorithm @alg-id]"
            ),
            context=line.strip()[:100],
            suggestion=f"{match[0]} → {reference}",
            severity="warning",
        )
    for _ in _ALGORITHM.finditer(line):
        yield Finding(
            line=number,
            code="algorithm_ref_bare_prefix",
            message=(
                "Use direct algorithm references such as @Alg-id or @alg-id, "
                "not bare Algorithm @alg-id"
            ),
            context=line.strip()[:100],
            severity="warning",
        )


CHECK = Check(
    group="refs",
    name="xref-case",
    report_name="xref-sentence-start-case",
    description="Flag crossref prefix casing that fights sentence position (MIT Press convention)",
    find=find,
    note="@Fig- at a sentence start, @fig- mid-sentence",
)
