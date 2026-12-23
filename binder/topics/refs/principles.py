r"""A principle has a ``pri-`` label, and prose cites that label.

Bad:  ``Principle 3``, ``@pri-iron-law``, or ``Principle \ref{nbk-x}``
Good: ``principle \ref{pri-iron-law}``
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_CALLOUT = re.compile(r"^:{3,}\s*\{([^}]*\.callout-principle(?![\w-])[^}]*)\}")
_LABEL = re.compile(r"#([A-Za-z0-9_-]+)")
_BAD_REFERENCES = (
    (
        "manual_principle_number",
        re.compile(r"\b[Pp]rinciple\s+\d+(?:\.\d+)?\b"),
        r"Avoid manual principle numbering; use Principle \ref{pri-*}",
    ),
    (
        "principle_ref_non_pri",
        re.compile(r"\b[Pp]rinciple\s+\\ref\{(?!pri-)([^}]+)\}"),
        r"Principle references must point to \ref{pri-*}",
    ),
    (
        "principle_citation_syntax",
        re.compile(r"@pri-[A-Za-z0-9_-]+"),
        r"Use Principle \ref{pri-*}, not @pri-* citation syntax",
    ),
)


def find(page: Page) -> Iterator[Finding]:
    """Report principles with the wrong label and references that do not use it."""
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        for code, message in (*_label_problems(text), *_reference_problems(line)):
            yield Finding(number, code, message, text[:160])


def _label_problems(text: str) -> Iterator[tuple[str, str]]:
    """Yield what is wrong with the label of a principle that opens on this line."""
    callout = _CALLOUT.match(text)
    if callout:
        labels = _LABEL.findall(callout[1])
        if not any(label.startswith("pri-") for label in labels):
            yield "principle_missing_pri_id", "Principle callout must use a semantic #pri-* ID"
        if any(label.startswith("nte-") for label in labels):
            yield (
                "principle_uses_note_id",
                "Principle callout uses #nte-*; use #pri-* for principles",
            )


def _reference_problems(line: str) -> Iterator[tuple[str, str]]:
    """Yield each wrong way to cite a principle that the line contains."""
    for code, pattern, message in _BAD_REFERENCES:
        if pattern.search(line):
            yield code, message


CHECK = Check(
    group="refs",
    name="principles",
    report_name="principles",
    description="Principle callout IDs and reference mechanics",
    find=find,
    note="principles use #pri-* IDs and Principle \\ref{pri-*}",
)
