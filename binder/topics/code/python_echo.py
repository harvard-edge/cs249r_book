"""Every Python cell hides its code.

Bad, because the reader sees the source of the cell:

    ```{python}
    class TrainingCost:

Good:

    ```{python}
    #| echo: false
    class TrainingCost:
"""

from __future__ import annotations

import re
from itertools import takewhile
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import cells

_HIDDEN = re.compile(r"#\|\s*echo\s*:\s*false", re.IGNORECASE)


def _is_option(line: str) -> bool:
    """Return True for a line that Quarto still reads as cell options, or a blank one."""
    return not line.strip() or line.strip().startswith("#|")


def find(page: Page) -> Iterator[Finding]:
    """Report cells whose options do not include ``echo: false``."""
    for cell in cells(page):
        options = takewhile(_is_option, cell.source.splitlines())
        if not any(_HIDDEN.search(line) for line in options):
            yield Finding(
                line=cell.line,
                code="python_missing_echo_false",
                message="Python block must include #| echo: false, or its code is printed",
                context=page.lines[cell.line - 1].strip()[:120],
                suggestion="Add `#| echo: false` as the first line after ```{python}",
            )


CHECK = Check(
    group="code",
    name="python-echo",
    report_name="python-echo",
    description="Check Python blocks have echo: false",
    find=find,
    note="echo: false on python blocks",
)
