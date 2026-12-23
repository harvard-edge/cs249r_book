r"""The noun before a callout reference is written like any other word.

Bad:  ``in Napkin Math \ref{nbk-x}`` and ``in Napkin math \ref{nbk-x}``
Good: ``in napkin math \ref{nbk-x}`` and, to open a sentence, ``Napkin math \ref{nbk-x}``

"Notebook" is retired; write "napkin math". Headings belong to ``headers --scope case``.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.refs.callouts import NOUNS
from binder.topics.refs.markdown import Position, sentence_position

_NOUN = "|".join(f"(?:{noun})" for noun in NOUNS.values())
_REFERENCE = re.compile(
    rf"(?<![\w-])({_NOUN})[\s~]*\\ref\{{({'|'.join(NOUNS)})-[^}}]+\}}", re.IGNORECASE
)
_FOOTNOTE_START = re.compile(r"^\s*\[\^fn-[^\]]+\]:\s*$")


def find(page: Page) -> Iterator[Finding]:
    """Report each noun that is retired or has the wrong capitals."""
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        if text.startswith(("#", ":::", "<!--")):
            continue
        for match in _REFERENCE.finditer(line):
            if not re.fullmatch(NOUNS[match[2].lower()], match[1], re.IGNORECASE):
                continue  # a noun for another type of callout
            if _FOOTNOTE_START.match(line[: match.start()]):
                position = Position.START
            else:
                position = sentence_position(page.lines, number, match.start(), match.end())
            if problem := _problem(match[1], position):
                yield Finding(number, *problem, text[:120])


def _problem(noun: str, position: Position) -> Optional[tuple[str, str]]:
    """Return the code and message for a wrong noun, or None."""
    if noun.lower().startswith("notebook"):
        return (
            "callout_ref_retired_noun",
            f'"{noun} \\ref{{nbk-...}}" uses the retired noun; write "napkin math"',
        )
    first, *rest = re.split(r"[ -]", noun)
    if any(word[:1].isupper() for word in rest):
        correct = " ".join([first, *(word.lower() for word in rest)])
        return "callout_ref_title_case", f'"{noun}" is Title Case; write "{correct}"'
    if noun[0].isupper() and position is Position.MIDDLE:
        return (
            "callout_ref_mid_sentence_capital",
            f'"{noun}" is mid-sentence; lowercase it ("{noun.lower()}")',
        )
    if noun[0].islower() and position is Position.START:
        correct = noun[0].upper() + noun[1:]
        return (
            "callout_ref_sentence_start_lowercase",
            f'"{noun}" starts a sentence; capitalize the first letter only ("{correct}")',
        )
    return None


CHECK = Check(
    group="refs",
    name="callout-ref-case",
    report_name="callout-ref-case",
    description="Custom callout reference nouns follow sentence position",
    find=find,
    note='"napkin math \\ref{}" mid-sentence, "Napkin math \\ref{}" at a start; never Title Case',
)
