"""Every BibTeX entry has its required fields and a complete author list.

Bad: ``author = {Vaswani, Ashish and others et al.}``. Good: every author by name.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.bib.entries import accepted, entries, label
from binder.topics.bib.schema import validate_entry
from binder.topics.check import Check, Finding, Page

BASELINE = "bib_lint_baseline.json"


def find(page: Page) -> Iterator[Finding]:
    """Report the errors in ``schema.py`` that the baseline does not forgive."""
    try:
        found = entries(page)
    except ValueError as exc:
        yield Finding(line=0, code="parse-error", message=f"PARSE ERROR: {exc}")
        return
    forgiven = accepted(page, BASELINE)
    for entry in found:
        for broken in validate_entry(entry):
            if broken.severity == "error" and (entry.key, broken.rule) not in forgiven:
                yield Finding(
                    line=entry.start_line,
                    code=broken.rule,
                    message=f"{label(entry)} — {broken.message}",
                )


CHECK = Check(
    group="bib",
    name="hygiene",
    report_name="bib-hygiene",
    description="BibTeX entries have their required fields and full author lists",
    find=find,
    note="required fields, complete author lists, no characters that break the PDF",
    suffix=".bib",
)
