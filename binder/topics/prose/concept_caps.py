"""Concepts are lowercase in prose.

Bad: ``The model hits the Memory Wall.`` Good: ``The model hits the memory wall.``

``rules/concept_terms.yaml`` lists the concepts. Bold text, captions, and callout
titles follow the rule too. Headings, table headers, index entries, principle
callouts, and the start of a sentence keep their capitals, and so do the named
works and principles below.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.protected_contexts import (
    LineState,
    LineWalker,
    heading_level,
    inline_protected_spans,
    is_python_chunk_option,
    is_sentence_start,
    is_table_header_row,
    is_table_row,
    position_in_spans,
)
from binder.cli.core.rule_files import rule_data
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import replace_spans

TERMS_FILE = "concept_terms.yaml"

_PRINCIPLES = re.compile(
    "Data Gravity Invariant|Data as Code Invariant|Iron Law of Machine Learning Fleet Efficiency"
)


_TITLE = re.compile(r'title="[^"]*"')


def find(page: Page) -> Iterator[Finding]:
    """Report each concept that has capitals where it should not."""
    for line, state, number in LineWalker(page.text):
        if _keeps_capitals(line, state):
            continue
        edits = [
            (match.start(), match.end(), lowercase)
            for term, lowercase in concept_terms().items()
            for match in re.finditer(re.escape(term), line)
            if not _is_correct(line, match)
        ]
        for start, end, lowercase in edits:
            yield Finding(
                number,
                "concept-term-capitalization",
                f"{line[start:end]} -> {lowercase}",
                context=line[:160],
                suggestion=replace_spans(line, edits),
            )


def concept_terms() -> dict[str, str]:
    """Return each concept as it is wrongly capitalized, with its lowercase form."""
    return rule_data(TERMS_FILE).get("terms") or {}


def title_names() -> set[str]:
    """Return the named laws that keep their capitals in a callout title."""
    return set(rule_data(TERMS_FILE).get("title_names") or [])


def is_named_work(text: str, term: str, end: int) -> bool:
    """Return True for Hennessy and Patterson's law and for Sutton's essay."""
    if term == "Iron Law":
        return text.startswith(" of Processor Performance", end)
    return term == "Bitter Lesson" and bool(re.search('"(?:The )?Bitter Lesson"|Sutton', text))


def _keeps_capitals(line: str, state: LineState) -> bool:
    """Return True for lines that hold no prose, or hold names in headline style."""
    text = line.lstrip()
    return (
        state.hidden
        or is_python_chunk_option(line)
        or ".callout-principle" in line
        or (text.startswith(":::") and 'title="' not in line)
        or heading_level(line) is not None
        or is_table_header_row(line)
        or (is_table_row(line) and "\\ref{pri-" in line)  # a row that lists principles
    )


def _is_correct(line: str, match: re.Match[str]) -> bool:
    """Return True where a capitalized concept is right."""
    start, end = match.span()
    return (
        is_sentence_start(line, start)
        or any(p.start() <= start and end <= p.end() for p in _PRINCIPLES.finditer(line))
        or position_in_spans(start, inline_protected_spans(line, attributes=False))
        or is_named_work(line, match[0], end)
        or (
            match[0] in title_names()
            and line.lstrip().startswith(":::")
            and any(t.start() <= start and end <= t.end() for t in _TITLE.finditer(line))
        )
    )


CHECK = Check(
    group="prose",
    name="concept-caps",
    report_name="concept-caps",
    description="concept-term lowercase in prose (§10.3)",
    find=find,
    note="iron law, memory wall lowercase (§10.3)",
    rule_file=TERMS_FILE,
)
