r"""A numbered callout is cited with ``\ref{...}``, not ``@...``.

Bad:  ``napkin math @nbk-x``, which prints the noun twice
Bad:  ``the example (example \ref{exmp-x})``
Good: ``napkin math \ref{nbk-x}`` and ``the example (\ref{exmp-x})``
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.callout_blocks import BLOCKS_FILE, duplicate_callout_nouns, numbered_prefixes
from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report each ``@`` reference to a callout and each repeated noun."""
    at_reference = re.compile(rf"@((?:{'|'.join(numbered_prefixes())})-[\w-]+)")
    nouns_union = "|".join(re.escape(n) for n in duplicate_callout_nouns())
    noun_twice = re.compile(rf"\b({nouns_union})\s*\(\s*\1\s*\\ref\{{", re.IGNORECASE)
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        if text.startswith("#|"):
            continue
        for label in at_reference.findall(line):
            yield Finding(
                line=number,
                code="callout_at_ref",
                message=(
                    f"@{label} references a custom numbered callout; use \\ref{{{label}}} "
                    "instead (the @-form prints the noun too)"
                ),
                context=text[:100],
                suggestion=f"Replace @{label} with \\ref{{{label}}}",
            )
        if twice := noun_twice.search(line):
            yield Finding(
                line=number,
                code="duplicate_callout_noun",
                message=(
                    f"Duplicate callout noun '{twice[1]} (\\ref{{...}})' — use (\\ref{{...}}) "
                    "when noun is already outside parentheses"
                ),
                context=text[:100],
                suggestion="Remove duplicate callout noun inside parens: change to '(\\ref{...})'",
            )


CHECK = Check(
    group="refs",
    name="callout-ref-form",
    report_name="callout-ref-form",
    description="Custom numbered callouts must use \\ref{id}, not @id",
    find=find,
    note="numbered callouts are referenced with \\ref{id}, never @id",
    rule_file=BLOCKS_FILE,
)
