"""A footnote is a margin note, not an essay.

Aim for two to four sentences. This check lists the notes over 100 words, the
ones worth trimming or moving into the text. It is a guide, not a gate: it runs
only when asked for, because any finding, even a warning, would block a commit.

It counts words because words fill the margin: two long sentences can take more
room than four short ones. Citations and index entries are not counted. A
formula or an inline value counts as one word.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_LONG = 100
_DEFINITION = re.compile(r"^\s*\[\^(fn-[a-z0-9-]+)\]:\s*(.+)$")
_NOT_PRINTED = re.compile(r"\\index\{(?:[^{}]|\{[^{}]*\})*\}|\[[^\[\]]*@[^\[\]]*\]")
_ONE_WORD = re.compile(r"`[^`]+`|\$[^$]+\$|\]\([^)]*\)")
_WORD = re.compile(r"\S*\w\S*")


def find(page: Page) -> Iterator[Finding]:
    """Report each definition longer than 100 words."""
    for number, line in enumerate(page.lines, 1):
        match = _DEFINITION.match(line)
        if not match:
            continue
        words = count_words(match[2])
        if words > _LONG:
            yield Finding(
                line=number,
                code="footnote_long",
                message=(
                    f"Footnote '[^{match[1]}]' has {words} words, which is long for the "
                    f"margin (guide: {_LONG}). Trim it, or move part of it into the text."
                ),
                context=line.strip()[:100],
                severity="warning",
            )


def count_words(body: str) -> int:
    """Count the words a reader sees in a footnote body."""
    return len(_WORD.findall(_ONE_WORD.sub("x", _NOT_PRINTED.sub("", body))))


CHECK = Check(
    group="footnotes",
    name="length",
    report_name="footnote-length",
    description="List footnotes long enough to crowd the margin (over 100 words)",
    find=find,
    note="opt-in: notes over 100 words",
    default=False,
)
