"""A footnote does not define a basic unit or term the reader can look up.

Bad: ``[^fn-a]: **Joule**: The SI unit of energy.``
Good: ``[^fn-a]: **Joule**: Moving one bit from DRAM costs about 10 pJ.``
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.rule_files import rule_data
from binder.topics.check import Check, Finding, Page

RULES_FILE = "prose_rules.yaml"
_DEFAULT_GLOSSES = (r"SI\s+unit", r"basic\s+unit", r"fundamental\s+unit", r"standard\s+CS")


def _basic_definition_pattern() -> re.Pattern[str]:
    raw = rule_data(RULES_FILE).get("footnote_basic_definitions")
    branches = [str(x) for x in raw if str(x)] if isinstance(raw, list) and raw else list(_DEFAULT_GLOSSES)
    return re.compile(
        r"^\[\^(fn-[a-z0-9-]+)\]:\s*(?:\*+[^*]+\*+:)?\s*(?:The|An?)\s+(?:"
        + "|".join(branches)
        + r")\b",
        re.I,
    )


def find(page: Page) -> Iterator[Finding]:
    """Report each definition that opens like a dictionary entry."""
    pattern = _basic_definition_pattern()
    for number, line in enumerate(page.lines, 1):
        match = pattern.match(line.strip())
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
    rule_file=RULES_FILE,
)
