"""Every citation in a chapter has an entry in ``books/references.bib``.

Bad: ``[@vaswani2107]``. Good: ``[@vaswani2017attention]``.

``refs --scope citations`` reports each missing key once per chapter when a chapter is
committed. This check reports every place, and runs when the bibliography changes.
"""

from __future__ import annotations

from typing import Iterator, Sequence

from binder.cli.core.citations import BIBLIOGRAPHY, citations, in_the_book
from binder.topics.bib.entries import cited_keys
from binder.topics.check import Check, Finding, Page


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each citation whose key is not in the bibliography."""
    pages = [page for page in pages if in_the_book(page.path)]
    known = cited_keys(pages[0]) if pages else set()
    for page in pages:
        for number, key in citations(page.text):
            if key not in known:
                yield page, _missing(page, number, key)


def _missing(page: Page, number: int, key: str) -> Finding:
    return Finding(
        line=number,
        code="bib_missing_citation",
        message=f"Citation @{key} is not in {BIBLIOGRAPHY}.",
        context=page.lines[number - 1].strip()[:220],
        suggestion=(
            "Fix the key's spelling, or add the entry with "
            "./binder/binder bib add --doi <doi> (or --arxiv/--url/--isbn)."
        ),
    )


CHECK = Check(
    group="bib",
    name="integrity",
    report_name="bib-integrity",
    description="Every citation in the book has an entry in the bibliography",
    find_across=find_across,
    note="every citation has an entry in books/references.bib",
)
