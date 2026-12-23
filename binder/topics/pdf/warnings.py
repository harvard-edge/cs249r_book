"""No Python warnings are printed in the book.

Bad::

    /tmp/ipykernel/123.py:4: UserWarning: Tight layout not applied

Fix the cell that causes the warning. ``check code --scope exec`` runs the cells.

``verify`` also finds these, along with other Python errors. This check gives the line of
the PDF's text and shows it.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.pdf.built import text_of


def find(page: Page) -> Iterator[Finding]:
    """Report each line of a PDF's text that has a warning."""
    for number, line in enumerate(text_of(page.file).splitlines(), 1):
        if "UserWarning" in line:
            yield Finding(
                number,
                "pdf_userwarning",
                "UserWarning text found in PDF output (line = pdftotext line)",
                line.strip()[:200],
                "Find the LEGO cell that emits the warning and fix or silence it at the source; "
                "./binder/binder check code --scope exec runs the cells.",
                severity="warning",
            )


CHECK = Check(
    group="pdf",
    name="pdf-warnings",
    report_name="pdf-warnings",
    description="PDF UserWarning scan",
    find=find,
    suffix=".pdf",
    binary=True,
    needs="pdftotext",
    default=False,
)
