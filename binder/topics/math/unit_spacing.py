"""A space separates a number from its unit.

Bad: ``100ms``, ``4GB``. Good: ``100 ms``, ``4 GB``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.rule_files import rule_terms
from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import excerpt, text_with_units

ALLOWLIST = "unit_allowlist.yaml"

_GLUED = re.compile(r"\d+(?:\.\d+)?(?:ms|GB|TB|MB|KB|Gbps|Mbps|Tbps|TFLOPS|GFLOPS|W)\b")
_TOKEN = re.compile(r"[^\W_-]*(?:-[^\W_-]*)*")


def find(page: Page) -> Iterator[Finding]:
    """Report glued units, except in names such as ``A100-SXM4-80GB``."""
    allowed = rule_terms(ALLOWLIST, "tokens")
    for number, prose, line in text_with_units(page):
        for match in _GLUED.finditer(prose):
            if match[0] not in allowed and _whole_token(line, match) not in allowed:
                yield Finding(
                    line=number,
                    code="unit_spacing",
                    message="Insert space between number and unit (e.g. 100 ms not 100ms, 4 GB not 4GB)",
                    context=excerpt(line, *match.span(), before=2, after=5),
                    severity="warning",
                )


def _whole_token(line: str, match: re.Match[str]) -> str:
    """Return the run of letters, digits, and hyphens around a match."""
    before = _TOKEN.match(line[: match.start()][::-1])[0][::-1]
    return before + match[0] + _TOKEN.match(line[match.end() :])[0]


CHECK = Check(
    group="numbers",
    name="unit-spacing",
    report_name="unit-spacing",
    description="Require space between number and unit (book-prose.md)",
    find=find,
    note="100 ms, not 100ms",
    rule_file=ALLOWLIST,
)
