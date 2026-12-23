"""No space comes between a computed value and its percent sign.

Bad: ```{python} share_str` %``. Good: ```{python} share_str`%``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import excerpt

_SPACED = re.compile(r"`[^`]*`\s+%")


def find(page: Page) -> Iterator[Finding]:
    """Report inline code followed by a space and a percent sign."""
    for number, line in lines_outside_code(page.lines):
        for match in _SPACED.finditer(line):
            yield Finding(
                line=number,
                code="percent_spacing",
                message="Remove space between value and % (use e.g. `{python} x`% not `{python} x` %)",
                context=excerpt(line, *match.span(), before=5),
            )


CHECK = Check(
    group="numbers",
    name="percent-spacing",
    report_name="percent-spacing",
    description="No space between inline value and % in QMD prose",
    find=find,
    note="no space before %",
)
