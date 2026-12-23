"""BibTeX fields follow one style: full names, sentence case, plain DOIs.

Bad: ``journal = {Proc. IEEE}``. Good: ``journal = {Proceedings of the IEEE}``.

Older entries that break these rules are listed in the baseline; new ones fail.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.bib.entries import accepted, entries, label
from binder.topics.bib.schema import validate_entry
from binder.topics.check import Check, Finding, Page

BASELINE = "bib_lint_style_baseline.json"

_FIXES = {
    "author-initials-only": "Write the first names if the authors publish them.",
    "article-missing-volume": "Add the journal volume, or correct the entry if it is a preprint.",
    "booktitle-suspect-acronym-only": "Write the full venue name, then the acronym in parentheses.",
    "publisher-not-canonical": (
        "Use the publisher's official name; if it is right, add it to CANONICAL_PUBLISHERS "
        "in binder/topics/bib/schema.py."
    ),
    "title-appears-all-caps": "Use sentence case, with braces around acronyms and proper nouns.",
    "booktitle-appears-all-caps": "Write the full venue name, then the acronym in parentheses.",
    "title-suspect-titlecase-function": "Lowercase the ordinary words, unless it is a name.",
    "title-trailing-period": "Remove the period at the end of the title.",
    "pages-single-hyphen": "Write the range with two hyphens: 123--145.",
    "pages-has-prefix": "Remove p. or pp. and keep the range.",
    "doi-with-prefix": "Remove https://doi.org/ and keep the DOI.",
    "journal-abbreviated": "Write the journal's full name.",
    "forbidden-field": "Remove the field, or move an organization to publisher.",
}


def find(page: Page) -> Iterator[Finding]:
    """Report the warnings and notes in ``schema.py`` that the baseline does not forgive."""
    forgiven = accepted(page, BASELINE)
    for entry in entries(page):
        for broken in validate_entry(entry):
            if broken.severity != "error" and (entry.key, broken.rule) not in forgiven:
                yield Finding(
                    line=entry.start_line,
                    code=f"bib_style_{broken.rule}",
                    message=f"{label(entry)} — {broken.message}",
                    context=label(entry),
                    suggestion=_FIXES[broken.rule],
                )


CHECK = Check(
    group="bib",
    name="style",
    report_name="bib-style",
    description="BibTeX titles, names, venues, and publishers follow the house style",
    find=find,
    note="titles, author names, venues, and publishers; older entries are in a baseline",
    suffix=".bib",
)
