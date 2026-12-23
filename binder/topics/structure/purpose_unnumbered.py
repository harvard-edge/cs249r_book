"""A Purpose section has no number.

Bad: ``## Purpose``, which prints as "1.1 Purpose". Good: ``## Purpose {.unnumbered}``.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.structure.markdown import PURPOSE


def find(page: Page) -> Iterator[Finding]:
    """Report Purpose headings without the ``.unnumbered`` class."""
    for number, line in enumerate(page.lines, 1):
        if PURPOSE.match(line) and ".unnumbered" not in line:
            yield Finding(
                line=number,
                code="purpose_not_unnumbered",
                message="Purpose section must include {.unnumbered}",
                context=line.strip(),
                suggestion="## Purpose {.unnumbered .unlisted}",
            )


CHECK = Check(
    group="structure",
    name="purpose-unnumbered",
    report_name="purpose-unnumbered",
    description="Purpose sections have no number",
    find=find,
    note="Purpose sections have no number",
)
