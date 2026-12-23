"""No two entries share a key.

Bad: two entries that both start ``@article{smith2020,``. A citation of that key could
mean either one.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.bib.entries import entries, label
from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report each entry whose key an earlier entry already has."""
    first_line: dict[str, int] = {}
    for entry in entries(page):
        first = first_line.setdefault(entry.key, entry.start_line)
        if first != entry.start_line:
            yield Finding(
                line=entry.start_line,
                code="bib_duplicate_key",
                message=(
                    f"Duplicate citekey @{entry.key} (first defined at line {first}); "
                    f"a citation of @{entry.key} could mean either entry."
                ),
                context=label(entry),
                suggestion=(
                    f"Rename the second entry, for example @{entry.key}b, and update the "
                    "citations that mean it. If both are the same work, delete one."
                ),
            )


CHECK = Check(
    group="bib",
    name="duplicate-keys",
    report_name="bib-duplicate-keys",
    description="Every citekey must be unique across the bibliography",
    find=find,
    note="no two entries share a key",
    suffix=".bib",
)
