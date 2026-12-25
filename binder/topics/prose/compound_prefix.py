"""Words in ``rules/prose_rules.yaml`` (`compound_prefix_closeup`) close up without a hyphen.

Bad: ``pre-training on non-zero weights``
Good: ``pretraining on nonzero weights``

Other compounds, such as multi-layer, keep their hyphens. So do proper names,
such as Generative Pre-trained Transformer.
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Iterator

from binder.cli.core.protected_contexts import (
    LineWalker,
    default_line_skip,
    inline_protected_spans,
    is_table_row,
    position_in_spans,
)
from binder.cli.core.rule_files import rule_data
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import replace_spans

RULES_FILE = "prose_rules.yaml"
_DEFAULT_CLOSEUP = (
    "pre-train",
    "pre-training",
    "pre-trained",
    "pre-deployment",
    "pre-learning",
    "pre-process",
    "pre-processed",
    "pre-processing",
    "non-zero",
)
_BOLD = re.compile(r"\*\*[^*\n]+?\*\*")


@lru_cache(maxsize=1)
def _hyphenated_pattern() -> re.Pattern[str]:
    raw = rule_data(RULES_FILE).get("compound_prefix_closeup")
    words = [str(x) for x in raw if str(x)] if isinstance(raw, list) and raw else list(_DEFAULT_CLOSEUP)
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)


def find(page: Page) -> Iterator[Finding]:
    """Report each configured prefix word that has a hyphen, outside names and tables."""
    pattern = _hyphenated_pattern()
    for line, state, number in LineWalker(page.text):
        if default_line_skip(line, state) or is_table_row(line):
            continue
        edits = [
            (*match.span(), _close_up(match[0]))
            for match in pattern.finditer(line)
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
    """Return True in markup, in capitalized bold proper names, or before a capitalized word."""
    protected = list(inline_protected_spans(line))
    if match[0][:1].isupper():
        protected.extend(bold.span() for bold in _BOLD.finditer(line))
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
    rule_file=RULES_FILE,
)
