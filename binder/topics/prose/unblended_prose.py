"""A paragraph is not split across lines.

Bad, because the second line starts with a space::

    The model fits in memory.
     The next one does not.

Good: both sentences on one line.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report a line that starts with one space and a capital after a line ending in a period."""
    in_code = False
    for number, (before, line) in enumerate(zip(page.lines, page.lines[1:]), 2):
        if before.strip().startswith("```"):
            in_code = not in_code
        if in_code or not before.rstrip().endswith("."):
            continue
        if line[:1] == " " and line[1:2].isupper():
            yield Finding(
                number,
                "unblended_prose",
                "Paragraph likely split: line starts with space after period — "
                "merge into one paragraph",
                context=(line[:60] + "…" if len(line) > 60 else line).strip(),
                severity="warning",
            )


CHECK = Check(
    group="prose",
    name="unblended-prose",
    report_name="unblended-prose",
    description="Detect wrongly split paragraphs (leading space after period)",
    find=find,
    note="space after period",
)
