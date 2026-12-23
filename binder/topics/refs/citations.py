"""Every citation key is in the bibliography, ``books/references.bib``.

Bad: ``[@vaswani2107]``. Good: ``[@vaswani2017attention]``.

The commit hook runs this check on changed chapters. ``bib --scope integrity`` applies the
same rule to the whole book when the bibliography changes, and reports every place.
"""

from __future__ import annotations

from typing import Iterator, Sequence

from binder.cli.core.citations import (
    BIBLIOGRAPHY,
    bibliography_keys,
    citations,
    in_the_book,
)
from binder.topics.check import Check, Finding, Page


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each missing key once per page, where the page first cites it."""
    pages = [page for page in pages if in_the_book(page.path)]
    if not pages:
        return
    bibliography = pages[0].root / BIBLIOGRAPHY
    if not bibliography.is_file():
        yield (
            Page(BIBLIOGRAPHY, ""),
            Finding(
                line=0,
                code="bibliography_missing",
                message=(
                    f"Bibliography {BIBLIOGRAPHY} does not exist (or is a broken link), "
                    "so no citation was checked."
                ),
                suggestion="Restore books/references.bib, a link to ../bibs/references.bib.",
            ),
        )
        return
    entries = bibliography_keys(bibliography.read_text(encoding="utf-8"))
    for page in pages:
        first: dict[str, int] = {}
        for number, key in citations(page.text):
            if key not in entries:
                first.setdefault(key, number)
        for key, number in sorted(first.items()):
            yield page, _missing(key, number)


def _missing(key: str, line: int) -> Finding:
    """Report a key that the bibliography does not have."""
    return Finding(
        line=line,
        code="missing_citation",
        message=f"Citation key @{key} is not in {BIBLIOGRAPHY}",
        context=f"@{key}",
        suggestion=(
            "Fix the key's spelling, or add the entry with "
            "./binder/binder bib add --doi <doi> (or --arxiv/--url/--isbn)."
        ),
    )


CHECK = Check(
    group="refs",
    name="citations",
    report_name="citations",
    description="Validate citation keys against bibliography files",
    find_across=find_across,
    note="every citation key is in the bibliography",
)
