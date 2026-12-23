"""Six words with "pre-" or "non-" are written without the hyphen.

Bad: ``pre-training on non-zero weights``

Good: ``pretraining on nonzero weights``

The list is complete on purpose. Other compounds, such as multi-layer, keep
their hyphens. So do names, such as Generative Pre-trained Transformer.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.protected_contexts import (
    LineWalker,
    default_line_skip,
    inline_protected_spans,
    is_table_row,
    position_in_spans,
)
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import replace_spans

_HYPHENATED = re.compile(
    r"\b(?:pre-(?:training|trained|deployment|learning|processing)|non-zero)\b", re.IGNORECASE
)
_BOLD = re.compile(r"\*\*[^*\n]+?\*\*")  # a definition, which may spell out a name


def find(page: Page) -> Iterator[Finding]:
    """Report each of the six words that has a hyphen, outside names and tables."""
    for line, state, number in LineWalker(page.text):
        if default_line_skip(line, state) or is_table_row(line):
            continue
        edits = [
            (*match.span(), _close_up(match[0]))
            for match in _HYPHENATED.finditer(line)
            if not _is_in_a_name(line, match)
        ]
        for start, end, closed in edits:
            yield Finding(
                number,
                "compound-prefix-closeup",
                f"{line[start:end]} -> {closed}",
                context=line[:160],
                suggestion=replace_spans(line, edits),
            )


def _is_in_a_name(line: str, match: re.Match[str]) -> bool:
    """Return True in bold text or markup, or before a capitalized word."""
    protected = inline_protected_spans(line) + [bold.span() for bold in _BOLD.finditer(line)]
    following = line[match.end() :].lstrip(" \t)")
    return position_in_spans(match.start(), protected) or following[:1].isupper()


def _close_up(word: str) -> str:
    """Remove the hyphen: Pre-Training becomes Pretraining, and PRE-TRAINING, PRETRAINING."""
    closed = word.replace("-", "")
    if word.isupper():
        return closed
    return closed[0] + closed[1:].lower()


CHECK = Check(
    group="prose",
    name="compound-prefix",
    report_name="compound-prefix",
    description="pre-/non- close-up (§10.8)",
    find=find,
    note="pre-/non- close-up (§10.8)",
)
