"""Name a record by what it holds, not banned coined nouns from ``rules/prose_rules.yaml``.

Bad: ``Keep a scenario ledger.`` Good: ``Keep a list of scenarios.``
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.rule_files import rule_data
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import COMMENT, INLINE_CODE, URL, blank, body_lines

RULES_FILE = "prose_rules.yaml"
_DEFAULT_RULES = (
    (
        re.compile(r"\bledgers?\b", re.IGNORECASE),
        "Name the record plainly for what it holds: list, log, table, record, or account.",
    ),
)


def _compiled_nouns() -> tuple[tuple[re.Pattern[str], str], ...]:
    raw = rule_data(RULES_FILE).get("banned_coined_nouns")
    if isinstance(raw, list) and raw:
        return tuple(
            (re.compile(str(item["pattern"]), re.IGNORECASE), str(item["replacement_hint"]))
            for item in raw
            if isinstance(item, dict) and item.get("pattern")
        )
    return _DEFAULT_RULES


def find(page: Page) -> Iterator[Finding]:
    """Report banned coined nouns wherever they print: headings, lists, tables, and captions."""
    rules = _compiled_nouns()
    for number, line in body_lines(page.lines):
        cleaned = blank(line, INLINE_CODE, URL, COMMENT)
        for pattern, hint in rules:
            for match in pattern.finditer(cleaned):
                yield Finding(
                    number,
                    "coined_noun",
                    f"'{match[0]}' is a banned coined noun. {hint}",
                    context=line.strip()[:140],
                )


CHECK = Check(
    group="prose",
    name="coined-nouns",
    report_name="coined-nouns",
    description="Records are named plainly, not banned coined nouns",
    find=find,
    note='no "ledger": name the record plainly (list, log, table, record)',
    rule_file=RULES_FILE,
)
