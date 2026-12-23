r"""A chapter spells out an abbreviation once, where it first uses it.

Bad: ``The DAG is rebuilt on every step.`` if the chapter has not explained DAG, or
``the directed acyclic graph (DAG)`` a second time.

Good: ``A directed acyclic graph (DAG) orders the work. The DAG is then scheduled.``

``DAG (directed acyclic graph)`` and ``directed acyclic graph [DAG]`` also count.
``rules/abbreviations.yaml`` lists the abbreviations. Footnotes and formal
definitions, marked with ``\index{...!definition}``, may spell a term out again.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from typing import Iterator, NamedTuple

from binder.cli.core.protected_contexts import (
    LineState,
    LineWalker,
    heading_level,
    inline_protected_spans,
    is_div_attribute_line,
    is_python_chunk_option,
    is_table_caption_line,
    is_table_row,
    position_in_spans,
)
from binder.cli.core.rule_files import rule_data
from binder.topics.check import Check, Finding, Page

ABBREVIATIONS_FILE = "abbreviations.yaml"

_FOOTNOTE = re.compile(r"^\s*\[\^[^\]]+\]:")
_DEFINITION_TAG = re.compile(r"\s*\\index\{[^{}]*!definition(?:![^{}]*)?\}", re.IGNORECASE)
# What may stand between a term and its abbreviation: spaces, bold, and index entries.
_BETWEEN = r"(?:\s|\*{1,3}|\\index\{[^{}]*\})*"


class _Abbreviation(NamedTuple):
    """One entry of the abbreviations file."""

    meaning: str  # "neural architecture search or network-attached storage"
    introduction: re.Pattern[str]  # the term beside the abbreviation, in either order
    alone: re.Pattern[str]  # the abbreviation, but not inside DP-SGD


def find(page: Page) -> Iterator[Finding]:
    """Report each abbreviation that is used before it is explained, or explained twice."""
    introduced: dict[str, int] = {}
    first_use: dict[str, tuple[int, str]] = {}
    explained: dict[str, list[tuple[int, str]]] = defaultdict(list)

    for line, state, number in LineWalker(page.text):
        if _is_markup(line, state) or not _any_abbreviation().search(line):
            continue
        is_prose = not _may_stay_short(line, state)
        markup = inline_protected_spans(line)
        for name, entry in _abbreviations().items():
            if name not in line:
                continue
            introductions = list(entry.introduction.finditer(line))
            for match in introductions:
                if position_in_spans(match.start(), markup):
                    continue  # an index entry does not explain anything to the reader
                introduced.setdefault(name, number)
                if is_prose and not _FOOTNOTE.match(line) and not _is_definition(line, match):
                    explained[name].append((number, line))
            if is_prose and name not in first_use and introduced.get(name, number) == number:
                skip = markup + [match.span() for match in introductions]
                uses = entry.alone.finditer(line)
                if any(not position_in_spans(use.start(), skip) for use in uses):
                    first_use[name] = (number, line)

    for name, (number, line) in first_use.items():
        if introduced.get(name) != number:
            yield _unexplained(name, number, line, introduced.get(name))
    for name, places in explained.items():
        for number, line in places[1:]:
            yield _explained_again(name, number, line, places[0][0])


def _is_markup(line: str, state: LineState) -> bool:
    """Return True for lines whose text is not part of the chapter."""
    return (
        state.hidden or state.in_tikz or is_python_chunk_option(line) or is_div_attribute_line(line)
    )


def _may_stay_short(line: str, state: LineState) -> bool:
    """Return True where an abbreviation needs no explanation, for lack of space."""
    return (
        state.in_tip_callout
        or state.in_checkpoint_callout
        or state.in_definition_callout
        or heading_level(line) is not None
        or is_table_row(line)
        or is_table_caption_line(line)
    )


def _is_definition(line: str, match: re.Match[str]) -> bool:
    r"""Return True for ``**Term (ABBREVIATION)**\index{Term!definition}``."""
    opening = line.rfind("**", 0, match.start())
    closing = line.find("**", match.end())
    return (
        opening >= 0
        and closing >= 0
        and not line[match.end() : closing].strip()
        and bool(_DEFINITION_TAG.match(line, closing + 2))
    )


def _unexplained(name: str, number: int, line: str, later: int | None) -> Finding:
    """Report an abbreviation used before the chapter explains it."""
    full = f"'{_abbreviations()[name].meaning} ({name})'"
    if later is None:
        where = "no introduction found in this file"
        fix = f"Expand at first use: {full}"
    else:
        where = f"first introduction is later, at line {later}"
        fix = (
            f"Move canonical expansion from line {later} to first use at line {number} "
            f"(or expand here and use bare '{name}' at line {later})"
        )
    return Finding(
        number,
        "abbreviation-first-use",
        f"First use of {name!r} without canonical expansion {full} ({where})",
        context=line[:160],
        suggestion=fix,
        severity="warning",
    )


def _explained_again(name: str, number: int, line: str, first: int) -> Finding:
    """Report a second explanation."""
    return Finding(
        number,
        "abbreviation-over-expansion",
        f"Repeat expansion of {name!r} at line {number}; the chapter already introduced it "
        f"at line {first}. Use the bare acronym here.",
        context=line[:160],
        suggestion=f"Replace repeat expansion with bare acronym '{name}' "
        f"(already introduced at line {first})",
        severity="warning",
    )


@lru_cache(maxsize=1)
def _abbreviations() -> dict[str, _Abbreviation]:
    """Compile the abbreviations file."""
    entries = {}
    for name, meanings in (rule_data(ABBREVIATIONS_FILE).get("canonical_expansions") or {}).items():
        meanings = [meanings] if isinstance(meanings, str) else meanings
        term = "|".join(r"\s+".join(map(re.escape, text.split())) + "s?" for text in meanings)
        short = re.escape(name) + "s?"
        entries[name] = _Abbreviation(
            meaning=" or ".join(meanings),
            introduction=re.compile(
                rf"\b(?i:{term}){_BETWEEN}(?:\({short}\)|\[{short}\])"
                rf"|\b{short}{_BETWEEN}\(\s*(?i:{term})\s*\)"
            ),
            alone=re.compile(rf"(?<![-\w]){short}(?![-\w])"),
        )
    return entries


@lru_cache(maxsize=1)
def _any_abbreviation() -> re.Pattern[str]:
    """Match any abbreviation, to pass over the many lines that have none."""
    return re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, _abbreviations()))})s?(?!\w)")


CHECK = Check(
    group="prose",
    name="abbreviation-first-use",
    report_name="abbreviation-first-use",
    description="expand abbreviations on first use (§10.5)",
    find=find,
    note="expand abbreviations on first use (§10.5)",
    # Glossaries and part openers list terms, and acknowledgments name people such as Adam.
    skip=("/glossary.qmd", "/parts/", "/acknowledgements.qmd"),
    rule_file=ABBREVIATIONS_FILE,
)
