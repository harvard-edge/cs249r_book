"""Every entry in the bibliography is cited somewhere in the book.

Opt-in: an uncited entry does no harm, because it is not printed.
"""

from __future__ import annotations

from typing import Iterator

from binder.cli.core.qmd import iter_qmd_files
from binder.topics.bib.entries import entries, label, repo_root
from binder.topics.bib.markdown import BOOK_FOLDERS, citations
from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report entries that no volume cites, whichever volume was asked for."""
    books = repo_root(page) / "books"
    cited = {
        key
        for folder in sorted(BOOK_FOLDERS)
        if (books / folder).is_dir()
        for chapter in iter_qmd_files(books / folder)
        for _, key in citations(chapter.read_text(encoding="utf-8"))
    }
    for entry in entries(page):
        if entry.key not in cited:
            yield Finding(
                line=entry.start_line,
                code="bib_orphan_entry",
                message=f"{label(entry)} is not cited in any volume.",
                context=label(entry),
                suggestion=f"Remove @{entry.key}, or cite it where it supports a claim.",
                severity="warning",
            )


CHECK = Check(
    group="bib",
    name="orphans",
    report_name="bib-orphans",
    description="Bibliography entries that no volume cites",
    find=find,
    note="entries that no volume cites",
    suffix=".bib",
    default=False,
)
