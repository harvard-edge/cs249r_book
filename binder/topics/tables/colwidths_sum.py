"""``tbl-colwidths`` percentages add up to 100.

Bad: ``tbl-colwidths="[40,40,30]"``. Good: ``tbl-colwidths="[36,36,28]"``.

Approved layout overrides live in ``books/config/binder/binder.yaml``
under ``overrides.approved_table_colwidths``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.project_config import resolve_approved_table_colwidths
from binder.topics.check import Check, Finding, Page

_COLWIDTHS = re.compile(r'tbl-colwidths="\[([0-9,\s]+)\]"')


def find(page: Page) -> Iterator[Finding]:
    """Report each set of widths that does not add up to 100."""
    approved = resolve_approved_table_colwidths()
    for number, line in enumerate(page.lines, 1):
        for match in _COLWIDTHS.finditer(line):
            widths = tuple(int(width) for width in match[1].split(",") if width.strip())
            if not widths or sum(widths) == 100 or (page.path, widths) in approved:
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
    rule_file="books/config/binder/binder.yaml",
)
