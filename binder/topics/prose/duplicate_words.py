"""No word is typed twice in a row.

Bad: ``Loading the the weights``. Good: ``Loading the weights``.

A few pairs are allowed, such as "had had" and the "log log" of an iterated logarithm.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import body_lines

_TWICE = re.compile(r"\b(\w{2,})\s+\1\b", re.IGNORECASE)
_ALLOWED = frozenset({"had", "that", "do", "bye", "bla", "cha", "go", "log"})
_NOT_PROSE = ("<", "\\", ":::", "#|", "%%|")


def find(page: Page) -> Iterator[Finding]:
    """Report each repeated word outside code, LaTeX, and HTML."""
    for number, line in body_lines(page.lines):
        text = line.strip()
        if text.startswith(_NOT_PROSE) and not text.startswith("<http"):
            continue
        for match in _TWICE.finditer(line):
            in_command = line[: match.start()].rstrip().endswith("\\")
            has_brace = "{" in line[match.start() : match.end() + 5]
            if match[1].lower() not in _ALLOWED and not in_command and not has_brace:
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
)
