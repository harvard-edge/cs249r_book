"""Purpose sections, learning objectives, and takeaways cite nothing.

They frame the chapter. A claim that needs a source is cited where the text teaches it.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.cli.core.validation_types import CITATION_REF_PATTERN, EXCLUDED_CITATION_PREFIXES
from binder.topics.check import Check, Finding, Page

_CALLOUT = re.compile(r"^:::+\s*\{[^}]*\.callout-(learning-objectives|takeaways)\b")
_OPENING = re.compile(r"^:::+\s*\{")
_CLOSING = re.compile(r"^:::+\s*$")
_SECTION = re.compile(r"^##\s+(Purpose\b)?")


def find(page: Page) -> Iterator[Finding]:
    """Report each citation in one of the three places."""
    in_purpose = False
    callout, depth = "", 0
    for number, line in lines_outside_code(page.lines):
        if section := _SECTION.match(line):
            in_purpose = section[1] is not None
        if callout:
            if _OPENING.match(line):
                depth += 1
            elif _CLOSING.match(line):
                depth -= 1
                if not depth:
                    callout = ""
                continue
        elif opening := _CALLOUT.match(line):
            callout, depth = opening[1], 1
        place = "purpose" if in_purpose else callout
        if place:
            for key in _bibliography_keys(line):
                yield Finding(
                    line=number,
                    code="citation_in_scaffold",
                    message=(
                        f"Bibliography citation @{key} appears in {place}. Purpose, learning "
                        "objectives, and takeaways should not carry citations."
                    ),
                    context=line.strip()[:220],
                    suggestion=f"Move @{key} to the passage or caption that teaches the claim.",
                )


def _bibliography_keys(line: str) -> Iterator[str]:
    """Yield the citation keys on a line, leaving out cross-references."""
    for key in CITATION_REF_PATTERN.findall(line):
        key = key.rstrip(".,;:)")
        reference = key.lower().startswith(EXCLUDED_CITATION_PREFIXES)
        if key and not reference and not re.match(r"\d+\.\d+", key):
            yield key


CHECK = Check(
    group="refs",
    name="scaffold-citations",
    report_name="scaffold-citations",
    description="No bibliography citations in Purpose, learning objectives, or takeaways",
    find=find,
    note="no bibliography citations in Purpose, learning objectives, or takeaways",
)
