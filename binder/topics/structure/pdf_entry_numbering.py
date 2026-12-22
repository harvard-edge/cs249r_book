"""The page that starts a volume does not turn off numbering for the whole PDF.

Bad: ``number-sections: false`` at the top level of ``index-vol1.qmd``.
Good: the same setting under ``format: html:``.

In a PDF, the settings of this page apply to the whole book. With numbering off, every
figure prints as "0.1".
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.structure.markdown import front_matter

_ENTRY_PAGE = re.compile(r"(^|/)(index-vol\d\.qmd|vol\d/index\.qmd|vol\d/frontmatter/about\.qmd)$")
_NUMBERING_OFF = re.compile(r"number-sections:\s*false\s*")


def find(page: Page) -> Iterator[Finding]:
    """Report the setting at the top level of an entry page."""
    if not _ENTRY_PAGE.search(page.path):
        return
    for number, line in front_matter(page):
        if _NUMBERING_OFF.fullmatch(line):
            yield Finding(
                line=number,
                code="pdf_entry_number_sections_off",
                message=(
                    "number-sections: false on a volume's first page turns off chapter "
                    "numbers in the whole PDF (figures print as 0.x)"
                ),
                context=line.strip(),
                suggestion="Move it under format: html:",
            )


CHECK = Check(
    group="structure",
    name="pdf-entry-numbering",
    report_name="pdf-entry-numbering",
    description="A volume's first page keeps numbering on in the PDF",
    find=find,
    note="a volume's first page keeps numbering on in the PDF",
    skip=("/_build/",),
    # Named in full, because a search for chapters leaves these pages out.
    suffix=(*(f"index-vol{number}.qmd" for number in range(1, 5)), "index.qmd", "about.qmd"),
)
