"""No ``@sec-`` reference points into a page without numbers.

Bad: ``see @sec-how-to-read`` when that page is ``.unnumbered``. The PDF has no number to
print, so it prints "?@sec-how-to-read". Good: "see the reader guide".
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.topics.check import Check, Finding, Page

_LABELED_HEADING = re.compile(r"^#{1,6} .*\{#(sec-[A-Za-z0-9_-]+)([^}]*)\}", re.MULTILINE)
_REFERENCE = re.compile(r"@[Ss](ec-[A-Za-z0-9_-]+)")


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report references to an unnumbered section, or to any section of an unnumbered page."""
    unnumbered = {label for page in pages for label in _unnumbered_labels(page)}
    for page in pages:
        for number, line in enumerate(page.lines, 1):
            for match in _REFERENCE.finditer(line):
                label = "s" + match[1].rstrip("-_")
                if label in unnumbered:
                    yield (
                        page,
                        Finding(
                            line=number,
                            code="unnumbered-sec-target",
                            message=(
                                f"@{label} points into an unnumbered page; the PDF prints ?@{label}"
                            ),
                            suggestion="Name the page in words, such as 'the reader guide'.",
                        ),
                    )


def _unnumbered_labels(page: Page) -> Iterator[str]:
    title = next((line for line in page.lines if line.startswith("# ")), "")
    for match in _LABELED_HEADING.finditer(page.text):
        if ".unnumbered" in title or ".unnumbered" in match[2]:
            yield match[1]


CHECK = Check(
    group="headers",
    name="unnumbered-target",
    report_name="unnumbered-sec-target",
    description="No @sec- reference points into an unnumbered page",
    find_across=find_across,
    note="a reference into an unnumbered page prints as ?@sec-; name the page in words",
)
