"""A figure label has hyphens, not underscores, which Quarto does not accept.

Bad: ``{#fig-memory_wall}``. Good: ``{#fig-memory-wall}``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_LABEL = re.compile(r"(?:\{#|@)(fig-[^}\s]+)")


def find(page: Page) -> Iterator[Finding]:
    """Report each figure label or reference with an underscore."""
    for number, line in lines_outside_code(page.lines):
        for label in _LABEL.findall(line):
            if "_" in label:
                yield Finding(
                    line=number,
                    code="fig_label_underscore",
                    message=f"Figure label contains underscore: {label} (use hyphens)",
                    context=line.strip()[:120],
                )


CHECK = Check(
    group="labels",
    name="fig-labels",
    report_name="fig-labels",
    description="Detect underscores in figure labels",
    find=find,
    note="figure labels have no underscores",
    default=False,
)
