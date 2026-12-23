"""A slash has no spaces around it.

Bad: ``training / inference``. Good: ``training/inference``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt, outside_comments

_SPACED = re.compile(r"[a-zA-Z0-9]\s+/\s+[a-zA-Z0-9]")


def find(page: Page) -> Iterator[Finding]:
    """Report each slash between spaces, outside chapter titles."""
    for number, line in outside_comments(lines_outside_code(page.lines)):
        if line.lstrip().startswith(("#|", "# ")):
            continue
        for match in _SPACED.finditer(line):
            yield Finding(
                number,
                "mitpress_spaced_slash",
                "Close up slash: word/word not word / word (§1)",
                context=excerpt(line, *match.span(), before=5, after=15),
                severity="warning",
            )


CHECK = Check(
    group="punctuation",
    name="slash",
    report_name="mitpress-spaced-slash",
    description="No spaced slashes in prose — use word/word (MIT Press §1)",
    find=find,
    note="training/inference, no spaces",
    default=False,
)
