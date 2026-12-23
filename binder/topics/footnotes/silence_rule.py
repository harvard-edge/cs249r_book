"""A footnote does not define a basic unit or term the reader can look up.

Bad: ``[^fn-a]: **Joule**: The SI unit of energy.``
Good: ``[^fn-a]: **Joule**: Moving one bit from DRAM costs about 10 pJ.``
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_BASIC_DEFINITION = re.compile(
    r"^\[\^(fn-[a-z0-9-]+)\]:\s*(?:\*+[^*]+\*+:)?\s*"
    r"(?:The|An?)\s+(?:SI\s+unit|basic\s+unit|fundamental\s+unit|standard\s+CS)\b",
    re.I,
)


def find(page: Page) -> Iterator[Finding]:
    """Report each definition that opens like a dictionary entry."""
    for number, line in enumerate(page.lines, 1):
        match = _BASIC_DEFINITION.match(line.strip())
        if match:
            yield Finding(
                line=number,
                code="footnote_silence_rule_violation",
                message=(
                    f"Footnote [^{match[1]}] begins with an elementary SI or CS 101 gloss. "
                    "Enforce Silence Rule: lead immediately with ML Systems tether."
                ),
                context=line.strip()[:120],
            )


CHECK = Check(
    group="footnotes",
    name="silence-rule",
    report_name="footnote-silence-rule",
    description="Footnotes must not open with elementary SI or CS 101 glosses",
    find=find,
    note="no elementary SI or CS 101 gloss definitions",
)
