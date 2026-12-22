"""Text in a figure prints at 6 points or more.

A figure drawn on a wide canvas shrinks to the width of the page, and its text shrinks with
it. Text of 8 pixels on a canvas 1,060 pixels wide prints at about 3 points.

``check figures --scope print-scale`` measures plots before the build. This check measures
every figure as printed. It ignores mathematical symbols, whose subscripts are small on
purpose, and pages with only one or two small pieces of text.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.pdf.built import missing_package

_SMALLEST = 6.0  # points
_CAPTION = re.compile(r"Figure (\d+\.\d+|[A-Z]\.\d+):")
_MATH_FONT = re.compile(r"math|cmsy|cmmi|cmex|msam|msbm|stix", re.I)


def find(page: Page) -> Iterator[Finding]:
    """Report the pages of a PDF whose figures have small text. ``line`` is the page."""
    try:
        import pymupdf
    except ImportError:
        yield missing_package("PyMuPDF")
        return
    with pymupdf.open(page.file) as document:
        for number, sheet in enumerate(document, 1):
            figures = sorted(set(_CAPTION.findall(sheet.get_text("text"))))
            if not figures:
                continue
            small = [
                span["size"]
                for block in sheet.get_text("dict")["blocks"]
                for line in block.get("lines", [])
                for span in line.get("spans", [])
                if span["text"].strip()
                and span["size"] < _SMALLEST
                and not _MATH_FONT.search(span["font"])
            ]
            if len(small) >= 3:
                yield Finding(
                    number,
                    "figure-font-floor",
                    f"Figure {', '.join(figures)}: {len(small)} text spans print below "
                    f"{_SMALLEST:g} pt (smallest {min(small):.1f} pt)",
                    suggestion="Enlarge the figure's text or shrink its canvas so text prints at "
                    f"{_SMALLEST:g} pt or more (line = PDF page).",
                    severity="warning",
                )


CHECK = Check(
    group="pdf",
    name="figure-font-floor",
    report_name="pdf-figure-font-floor",
    description="Printed figure text size",
    find=find,
    note="text on figure pages printing below 6 pt (excludes math fonts)",
    suffix=".pdf",
    binary=True,
    default=False,
)
