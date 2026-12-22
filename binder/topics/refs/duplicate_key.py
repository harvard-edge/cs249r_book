"""One citation does not name the same source twice.

Bad: ``[@moore1965; @moore1965]`` or ``[@moore1965] [@moore1965]``, which print
"(Moore 1965)" twice.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.refs.markdown import around, without_code_spans

_RULES = (
    (
        "duplicate_citation_key_in_bracket",
        re.compile(r"\[@(?P<key>[A-Za-z][\w:.-]*)(?:\s*;\s*@[\w:.-]+){0,8}\s*;\s*@(?P=key)\b"),
        "appears twice inside one cite group. Drop the redundant copy.",
    ),
    (
        "duplicate_citation_key_stacked",
        re.compile(r"\[@(?P<key>[A-Za-z][\w:.-]*)\][\s,;.]*\[@(?P=key)\b"),
        "appears in two adjacent cite brackets. Remove one, or put prose between them "
        "so that each cites its own claim.",
    ),
)


def find(page: Page) -> Iterator[Finding]:
    """Report each key repeated in one citation or in two side by side."""
    for number, line in lines_outside_code(page.lines):
        text = without_code_spans(line)
        for code, pattern, problem in _RULES:
            for match in pattern.finditer(text):
                yield Finding(
                    line=number,
                    code=code,
                    message=f"Same key @{match['key']} {problem}",
                    context=around(text, match, 10, 10),
                )


CHECK = Check(
    group="refs",
    name="duplicate-key",
    report_name="duplicate-citation-key",
    description='Flag "[@k; @k]" or "[@k] [@k]" — same-key citeproc dup',
    find=find,
    note='"[@k; @k]" or "[@k] [@k]" — same-key citeproc dup',
)
