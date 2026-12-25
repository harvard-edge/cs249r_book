"""No word is typed twice in a row.

Bad: ``Loading the the weights``. Good: ``Loading the weights``.

Allowed pairs (such as "had had" and "log log") live in ``rules/prose_rules.yaml``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.rule_files import rule_data
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import body_lines

RULES_FILE = "prose_rules.yaml"
_TWICE = re.compile(r"\b(\w{2,})\s+\1\b", re.IGNORECASE)
_DEFAULT_ALLOWED = frozenset({"had", "that", "do", "bye", "bla", "cha", "go", "log"})
_NOT_PROSE = ("<", "\\", ":::", "#|", "%%|")


def _allowed_words() -> frozenset[str]:
    section = rule_data(RULES_FILE).get("doubled_words_ok")
    if isinstance(section, dict) and isinstance(section.get("source_prose"), list):
        return frozenset(str(w).lower() for w in section["source_prose"])
    return _DEFAULT_ALLOWED


def find(page: Page) -> Iterator[Finding]:
    """Report each repeated word outside code, LaTeX, and HTML."""
    allowed = _allowed_words()
    for number, line in body_lines(page.lines):
        text = line.strip()
        if text.startswith(_NOT_PROSE) and not text.startswith("<http"):
            continue
        for match in _TWICE.finditer(line):
            in_command = line[: match.start()].rstrip().endswith("\\")
            has_brace = "{" in line[match.start() : match.end() + 5]
            if match[1].lower() not in allowed and not in_command and not has_brace:
                yield Finding(
                    number,
                    "duplicate_word",
                    f'Duplicate word: "{match[1]} {match[1]}"',
                    context=text[:120],
                    severity="warning",
                )


CHECK = Check(
    group="prose",
    name="duplicate-words",
    report_name="duplicate-words",
    description="Detect duplicate consecutive words (typos)",
    find=find,
    rule_file=RULES_FILE,
)
