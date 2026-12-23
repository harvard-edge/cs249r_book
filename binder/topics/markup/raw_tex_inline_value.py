r"""A computed value is not inside a LaTeX box.

Bad: ``\mbox{`{python} hours`}``. HTML drops the box and the number in it.
Good: the inline value on its own.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_BOXED_VALUE = re.compile(r"\\(?:mbox|hbox|makebox)\{[^{}]*`\{python\}")


def find(page: Page) -> Iterator[Finding]:
    """Report each line with a boxed value."""
    for number, line in lines_outside_code(page.lines):
        if _BOXED_VALUE.search(line):
            yield Finding(
                number,
                "raw_tex_inline_value",
                "Raw LaTeX box around an inline {python} value; HTML drops it. Remove the box.",
                context=line.strip()[:100],
            )


CHECK = Check(
    group="markup",
    name="raw-tex-inline-value",
    report_name="raw-tex-inline-value",
    description="Flag raw LaTeX boxes around inline {python} values",
    find=find,
    note="raw LaTeX box (\\mbox/\\hbox/\\makebox) around an inline {python} value hides it "
    "from HTML",
)
