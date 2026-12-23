"""Each volume reads as a book of its own.

Bad: ``This volume builds on Volume I.``

Good: ``This book assumes you know how one machine trains a model.``

Other volumes, such as a data volume or the volume of traffic, are fine.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import (
    COMMENT,
    DISPLAY_MATH,
    INDEX,
    INLINE_CODE,
    INLINE_MATH,
    URL,
    blank,
    body_lines,
    outside_display_math,
)

_CROSS_REFERENCE = re.compile(r"@[a-zA-Z0-9_-]+")
_LABEL = re.compile(r"\{#[^}]*\}")

_NUMBER = r"(?:I{1,3}|IV|V|VI{0,3}|IX|X|\d+)"
_SERIES = re.compile(
    r"\bthis\s+volume\b"
    r"|\bcompanion\s+volumes?\b"
    r"|\b(?:four|three|two)[\s-]volume\b"
    r"|\b(?:first|second|third|fourth|subsequent|preceding|previous|next|earlier|later)"
    r"\s+volume\b"
    rf"|\bVolume\s+{_NUMBER}\b"
    rf"|\bVol\.\s*{_NUMBER}\b"
    r"|\b(?:all|the)\s+(?:four|three|two|\d+)\s+volumes\b"
    r"|\b(?:the\s+current|the\s+entire|the\s+whole|this\s+entire)\s+volume\b"
    r"|\bacross\s+volumes\b"
    r"|\bother\s+volumes\b"
    r"|\bin\s+each\s+volume\b",
    re.IGNORECASE,
)


def find(page: Page) -> Iterator[Finding]:
    """Report each phrase that names a volume of the series, headings and captions included."""
    in_comment = False
    for number, line in outside_display_math(body_lines(page.lines)):
        if in_comment or ("<!--" in line and "-->" not in line):
            in_comment = "-->" not in line
            continue
        if line.lstrip().startswith(("#|", "%")):
            continue
        prose = blank(
            line, INLINE_CODE, DISPLAY_MATH, INLINE_MATH, INDEX, URL,
            _CROSS_REFERENCE, _LABEL, COMMENT,
        )
        for match in _SERIES.finditer(prose):
            yield Finding(
                number,
                "standalone_prose",
                f"Series-dependent volume reference '{match[0]}'. The book must be standalone; "
                "use 'this book' or describe the topic directly instead of referencing volumes.",
                context=line.strip()[:140],
            )


CHECK = Check(
    group="prose",
    name="standalone-prose",
    report_name="standalone-prose",
    description="No references to other volumes of the series",
    find=find,
    note="no series-dependent volume naming ('this volume', 'Volume I-IV')",
)
