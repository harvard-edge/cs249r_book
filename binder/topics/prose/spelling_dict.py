"""Words that have two spellings use the book's choice.

Bad: ``a tradeoff on a data set in pytorch``

Good: ``a trade-off on a dataset in PyTorch``

``rules/mitpress_terms.yaml`` lists the spellings. ``binder format mitpress-terms``
makes the same changes that this check reports.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.prose.format import TERMS_FILE, misspelled_terms


def find(page: Page) -> Iterator[Finding]:
    """Report each word that does not use the book's spelling."""
    for index, line, edits in misspelled_terms(page.lines):
        for start, end, right in edits:
            wrong = line[start:end]
            yield Finding(
                index + 1,
                "mitpress_spelling",
                f"Canonical spelling (§10.7): '{wrong}' → '{right}'. Auto-fix with "
                "'./binder/binder format mitpress-terms'.",
                context=line[max(0, start - 20) : end + 12].strip(),
                suggestion=f"{wrong} → {right}",
            )


CHECK = Check(
    group="prose",
    name="spelling-dict",
    report_name="spelling-dict",
    description="MIT Press canonical spellings §10.7 (trade-off, dataset, Wi-Fi, …)",
    find=find,
    note="canonical spellings (§10.7): trade-off, dataset, data center, Wi-Fi, …",
    skip=("/glossary/",),  # glossary entries are lowercase by convention
    rule_file=TERMS_FILE,
)
