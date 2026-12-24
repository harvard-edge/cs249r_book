"""Tables, figures, and boxes are numbered by chapter, and no number is used twice.

Bad::

    Table 8.2.1                 numbered by section
    napkin math 18.1            in an appendix of a book with 16 chapters
    Table 3.1: Costs            and later
    Table 3.1: Latencies

Good::

    Table 8.2
    napkin math B.1

A change to the LaTeX counters can cause any of these. The check also works on the PDF of one
chapter, where ``verify`` would complain about references to the chapters left out.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.pdf.built import chapters, counted, text_of, volume_of

# The number may be on the next line. A blank line means that it belongs to something else,
# such as a section heading below a page header that ends in "Case Study".
_BY_SECTION = re.compile(
    r"\b(?:Table|Figure|Listing|Algorithm|Lighthouse|Example|Case Study|"
    r"Systems Perspective)(?:[ \t]|\n(?!\s*\n))+(\d+\.\d+\.\d+(?:\.\d+)*)\b"
)
# No book has 100 chapters. A longer number is a value, such as "176.5 V" in a margin caption
# printed beside a line that ends in "checkpoint".
_BOX = re.compile(
    r"\b(?:Definition|Example|Lighthouse|Systems Perspective|napkin math|"
    r"Theorem|Checkpoint|Case Study|War Story)\s+(\d{1,2})\.\d+\b",
    re.I,
)
_TABLE_CAPTION = re.compile(r"\bTable\s+(\d+\.\d+):\s+([^\n]+)")
CODES = ("malformed-object-number", "appendix-callout-number", "duplicate-table-number")


def faults(text: str, volume: Optional[str]) -> Iterator[Finding]:
    """Yield the wrong numbers in a PDF's text."""
    by_section = Counter(match[0] for match in _BY_SECTION.finditer(text))
    for found, count in sorted(by_section.items()):
        message = (
            f'"{found}" appears in PDF text. Numbered objects should use chapter-local numbering '
            "such as Table 8.2, not subsection-shaped numbering such as Table 8.2.1."
        )
        yield counted("malformed-object-number", message, count)

    if volume:
        last = len(chapters(volume))
        beyond = [match[0] for match in _BOX.finditer(text) if int(match[1]) > last]
        if beyond:
            examples = "; ".join(dict.fromkeys(beyond[:3]))
            message = (
                "Appendix custom callouts use numeric chapter prefixes instead of appendix "
                f"letters. Examples: {examples}"
            )
            yield counted("appendix-callout-number", message, len(beyond))

    captions: dict[str, Counter[str]] = {}
    for number, caption in _TABLE_CAPTION.findall(text):
        captions.setdefault(number, Counter())[" ".join(caption.split())] += 1
    for number, found in sorted(captions.items()):
        if len(found) > 1:  # a table that continues on the next page repeats its caption
            message = (
                f"Table {number} is attached to multiple distinct captions in the PDF text: "
                + "; ".join(list(found)[:3])
            )
            yield counted("duplicate-table-number", message, sum(found.values()))


def find(page: Page) -> Iterator[Finding]:
    """Report wrong numbers in one PDF."""
    yield from faults(text_of(page.file), volume_of(page.file))


CHECK = Check(
    group="pdf",
    name="numbering",
    report_name="pdf-numbering",
    description="Built PDF object-numbering regression scan",
    find=find,
    suffix=".pdf",
    binary=True,
    needs="pdftotext",
)
