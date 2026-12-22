"""Every citation key is in the bibliography, ``books/references.bib``.

Bad: ``[@vaswani2107]``. Good: ``[@vaswani2017attention]``.
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.cli.core.validation_types import CITATION_REF_PATTERN, EXCLUDED_CITATION_PREFIXES
from binder.topics.check import Check, Finding, Page

BIBLIOGRAPHY = "references.bib"
_BOOK_FOLDERS = {"vol1", "vol2", "vol3", "vol4", "frontmatter", "backmatter"}
_ENTRY = re.compile(r"@\w+\{([^,\s]+)")
_NOT_PROSE = (  # where "@" does not cite: email addresses, CSS, code, and "Pass@k" in math
    re.compile(r"\A---\n.*?\n---\n", re.DOTALL),
    re.compile(r"<style\b[^>]*>.*?</style>", re.DOTALL),
    re.compile(r"```.*?```", re.DOTALL),
    re.compile(r"`[^`]+`"),
    re.compile(r"\$\$.*?\$\$", re.DOTALL),
    re.compile(r"(?<!\\)\$[^$\n]+\$"),
)


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each missing key once per page, where the page first cites it."""
    pages = [page for page in pages if _BOOK_FOLDERS & set(page.path.split("/"))]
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
    entries = set(_ENTRY.findall(bibliography.read_text(encoding="utf-8")))
    for page in pages:
        for key in sorted(_cited(page.text) - entries):
            yield page, _missing(page, key)


def _cited(text: str) -> set[str]:
    """Return the citation keys in the prose of a page."""
    for pattern in _NOT_PROSE:
        text = pattern.sub("", text)
    keys = {
        key.rstrip(".,;:")
        for key in CITATION_REF_PATTERN.findall(text)
        if not key.startswith(EXCLUDED_CITATION_PREFIXES)
    }
    return {key for key in keys if not re.match(r"\d+\.\d+", key)}


def _missing(page: Page, key: str) -> Finding:
    """Report a key that the bibliography does not have."""
    first = re.search(rf"@{re.escape(key)}(?![\w:+-])", page.text)
    return Finding(
        line=page.text.count("\n", 0, first.start()) + 1 if first else 1,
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
