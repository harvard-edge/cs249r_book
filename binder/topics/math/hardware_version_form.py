"""A space comes before an accelerator's version, as its maker writes it.

Bad: ``TPUv4``. Good: ``TPU v4``. Names in code, such as ``Hardware.Cloud.TPUv4``, stay.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_CLOSED = re.compile(r"(?<![\w.])(TPU)(v\d+[a-z]*)(?!\w)")
_NOT_PROSE = re.compile(r"\\index\{[^}]*\}|`[^`]*`|\{#[^}]*\}")


def find(page: Page) -> Iterator[Finding]:
    """Report closed version names outside code and index entries."""
    for number, line in lines_outside_code(page.lines):
        if line.strip().startswith("#|"):
            continue
        prose = _NOT_PROSE.sub("", line)
        for match in _CLOSED.finditer(prose):
            closed, spaced = match[0], f"{match[1]} {match[2]}"
            yield Finding(
                line=number,
                code="hardware_version_form",
                message=(
                    f"'{closed}' uses the closed version form. Canonical is the spaced form the "
                    f"vendor uses: FIX — replace `{closed}` with `{spaced}`. Leave the closed "
                    "form untouched inside code, `\\index{}` keys, and identifiers such as "
                    f"Hardware.Cloud.{closed} or {match[1].lower()}{match[2]}_bw_str; only "
                    "rendered prose, headings, captions and table cells are in scope."
                ),
                context=prose.strip()[:100],
                severity="warning",
            )


CHECK = Check(
    group="units",
    name="hardware-version-form",
    report_name="hardware-version-form",
    description="Accelerator version naming uses one canonical (spaced) form book-wide",
    find=find,
    note=(
        "accelerator version naming must use one form book-wide (canonical: spaced, 'TPU v4'); "
        "default=False until the corpus is normalized"
    ),
    default=False,
)
