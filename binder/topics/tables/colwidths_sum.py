"""``tbl-colwidths`` percentages add up to 100.

Bad: ``tbl-colwidths="[40,40,30]"``. Good: ``tbl-colwidths="[36,36,28]"``.

Added 2026-08-17, after restoring a copyeditor's PR brought back four sets of
widths that added up to 110.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_COLWIDTHS = re.compile(r'tbl-colwidths="\[([0-9,\s]+)\]"')

# PR #2094's copyedited Volume I layout uses these relative widths on purpose;
# Quarto normalizes them. Keep exceptions exact so any other set still fails.
_APPROVED = {("vol1/frontmatter/_conventions.qmd", (17, 85))}


def find(page: Page) -> Iterator[Finding]:
    """Report each set of widths that does not add up to 100."""
    for number, line in enumerate(page.lines, 1):
        for match in _COLWIDTHS.finditer(line):
            widths = tuple(int(width) for width in match[1].split(",") if width.strip())
            if not widths or sum(widths) == 100 or (page.path, widths) in _APPROVED:
                continue
            yield Finding(
                line=number,
                code="tbl_colwidths_sum",
                message=(
                    f"tbl-colwidths sums to {sum(widths)}, not 100; "
                    "rescale keeping the same proportions"
                ),
                context=f"[{match[1]}]",
            )


CHECK = Check(
    group="tables",
    name="colwidths-sum",
    report_name="table-colwidths-sum",
    description="tbl-colwidths vectors must sum to 100",
    find=find,
    note="tbl-colwidths vectors must sum to 100",
)
