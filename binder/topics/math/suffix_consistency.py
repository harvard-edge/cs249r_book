"""Rates in a formatter's ``suffix=`` use the slash form.

Bad: ``fmt(x, suffix=" Gbps")``, ``fmt(x, suffix=" TFLOPS")``.
Good: ``fmt(x, suffix=" GB/s")``, ``fmt(x, suffix=" TFLOP/s")``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import cell_lines

_SUFFIX = re.compile(r"""suffix\s*=\s*(["'])(.*?)\1""")
_BANNED = {
    " TFLOPS/s", " GFLOPS/s", " TFLOPS", " TFLOPs", " Gbps", " Mbps", " GBps", " TBps",
}


def find(page: Page) -> Iterator[Finding]:
    """Report banned ``suffix=`` values in cells."""
    for number, line in cell_lines(page):
        for match in _SUFFIX.finditer(line):
            if match[2] in _BANNED:
                yield Finding(
                    line=number,
                    code="suffix_banned_convention",
                    message=(
                        f'suffix="{match[2]}" uses a banned unit convention. '
                        "Rate units should use TFLOP/s, PFLOP/s, GB/s, etc. "
                        "(slash-s form, no trailing S pluralization)."
                    ),
                    context=line.strip()[:160],
                )


CHECK = Check(
    group="math",
    name="suffix-consistency",
    report_name="suffix-consistency",
    description="Blocklist for banned suffix= unit conventions in fmt() calls",
    find=find,
    note="banned suffix= values (TFLOPS, Gbps, etc.)",
)
