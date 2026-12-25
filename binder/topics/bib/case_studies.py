"""Every war story cites a source that is in the bibliography.

Bad: a box about a crash that cites nothing, or only "the incident archive". Good: a box
that cites the investigation report.

An audit in 2026 found war stories that cited reports nobody had written. A comment had
asked for real sources, and boxes were invented right below it, so the build checks.
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.cli.core.citations import BIBLIOGRAPHY, in_the_book
from binder.cli.core.rule_files import rule_data
from binder.topics.bib.entries import cited_keys
from binder.topics.bib.markdown import Story, stories
from binder.topics.check import Check, Finding, Page

RULES_FILE = "prose_rules.yaml"
_DEFAULT_UNNAMED = (
    r"investigation archives?",
    r"incident archive",
    r"statutory\s+\w+\s+archive",
    r"incident register",
    r"accident register",
    r"failure analysis report",
    r"internal incident log",
    r"proprietary incident",
)


def _unnamed_authority_pattern() -> re.Pattern[str]:
    raw = rule_data(RULES_FILE).get("unnamed_case_study_authorities")
    branches = [str(x) for x in raw if str(x)] if isinstance(raw, list) and raw else list(_DEFAULT_UNNAMED)
    return re.compile(r"\b(?:" + "|".join(branches) + r")", re.IGNORECASE)


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report war stories without a source, or with one that is not in the bibliography."""
    pages = [page for page in pages if in_the_book(page.path)]
    if not pages:
        return
    known = cited_keys(pages[0])
    if not known:
        message = f"{BIBLIOGRAPHY} is missing or empty, so no war story was checked."
        yield Page(BIBLIOGRAPHY, ""), Finding(0, "missing-bibliography", message)
        return
    for page in pages:
        for story in stories(page):
            for code, message in _problems(story, known):
                yield page, Finding(line=story.line, code=code, message=message)


def _problems(story: Story, known: set[str]) -> Iterator[tuple[str, str]]:
    for key in story.sources:
        if key not in known:
            yield (
                "unresolved-key",
                f"war story {story.title!r} cites @{key}, which is not in {BIBLIOGRAPHY}.",
            )
    if story.sources:
        return
    yield (
        "no-citation",
        f"war story {story.title!r} names no source. Cite an investigation report, a "
        "regulatory filing, a peer-reviewed paper, or the organization's own postmortem.",
    )
    authority = _unnamed_authority_pattern().search(story.body)
    if authority:
        yield (
            "unverifiable-body",
            f"war story {story.title!r} relies on {authority[0]!r} but cites nothing. "
            "Name the document.",
        )


CHECK = Check(
    group="sources",
    name="case-studies",
    report_name="case-studies",
    description="Every war story cites a source in the bibliography",
    find_across=find_across,
    note="every war story cites a source in the bibliography",
    rule_file=RULES_FILE,
)
