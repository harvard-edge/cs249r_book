r"""The noun before a callout reference is written like any other word.

Bad:  ``in Napkin Math \ref{nbk-x}`` and ``in Napkin math \ref{nbk-x}``
Good: ``in napkin math \ref{nbk-x}`` and, to open a sentence, ``Napkin math \ref{nbk-x}``

"Notebook" is retired; write "napkin math". Headings belong to ``headers --scope case``.
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Iterator, Optional

from binder.cli.core.callout_blocks import BLOCKS_FILE, callout_nouns
from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.refs.markdown import Position, sentence_position

_FOOTNOTE_START = re.compile(r"^\s*\[\^fn-[^\]]+\]:\s*$")


@lru_cache(maxsize=1)
def _compiled() -> tuple[dict[str, str], re.Pattern[str]]:
    nouns = callout_nouns()
    noun_alt = "|".join(f"(?:{noun})" for noun in nouns.values())
    ref_re = re.compile(
        rf"(?<![\w-])({noun_alt})[\s~]*\\ref\{{({'|'.join(nouns)})-[^}}]+\}}",
        re.IGNORECASE,
    )
    return nouns, ref_re


def find(page: Page) -> Iterator[Finding]:
    """Report each noun that is retired or has the wrong capitals."""
    nouns, reference_re = _compiled()
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        if text.startswith(("#", ":::", "<!--")):
            continue
        for match in reference_re.finditer(line):
            if not re.fullmatch(nouns[match[2].lower()], match[1], re.IGNORECASE):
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
    rule_file=BLOCKS_FILE,
)
