"""Concepts are lowercase in prose.

Bad: ``The model hits the Memory Wall.`` Good: ``The model hits the memory wall.``

``rules/concept_terms.yaml`` lists the concepts, exempt principle names, and named works.
Bold text, captions, and callout titles follow the rule too. Headings, table headers,
index entries, principle callouts, and the start of a sentence keep their capitals.
"""

from __future__ import annotations

import re
from functools import lru_cache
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


@lru_cache(maxsize=4)
def _exempt_principles_pattern() -> re.Pattern[str] | None:
    raw = rule_data(TERMS_FILE).get("exempt_principles")
    items = (
        [str(x) for x in raw if str(x)]
        if isinstance(raw, list)
        else [
            "Data Gravity Invariant",
            "Data as Code Invariant",
            "Iron Law of Machine Learning Fleet Efficiency",
        ]
    )
    return re.compile("|".join(re.escape(p) for p in items)) if items else None


def is_named_work(text: str, term: str, end: int) -> bool:
    """Return True for named works declared in ``concept_terms.yaml`` (such as Sutton's essay)."""
    raw = rule_data(TERMS_FILE).get("named_works")
    if isinstance(raw, list) and raw:
        for entry in raw:
            if not isinstance(entry, dict) or entry.get("term") != term:
                continue
            prefix = entry.get("following_prefix")
            if isinstance(prefix, str) and text.startswith(prefix, end):
                return True
            pat = entry.get("line_pattern")
            if isinstance(pat, str) and re.search(pat, text):
                return True
        return False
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
        or (is_table_row(line) and "\\ref{pri-" in line)
    )


def _is_correct(line: str, match: re.Match[str]) -> bool:
    """Return True where a capitalized concept is right."""
    start, end = match.span()
    principles = _exempt_principles_pattern()
    return (
        is_sentence_start(line, start)
        or (
            principles is not None
            and any(p.start() <= start and end <= p.end() for p in principles.finditer(line))
        )
        or position_in_spans(start, inline_protected_spans(line, attributes=False))
        or is_named_work(line, match[0], end)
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
