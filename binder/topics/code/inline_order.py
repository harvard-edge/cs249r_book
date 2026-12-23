"""An inline reference comes after the cell that defines it.

Quarto runs a page from top to bottom, so a reference above its cell fails the build:

    Training costs `{python} TrainingCost.total_str`.

    ```{python}
    class TrainingCost:
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import cells

_REFERENCE = re.compile(r"`\{python\}\s*([A-Za-z_]\w*)(?:\.\w+)*\s*`")


def find(page: Page) -> Iterator[Finding]:
    """Report references to a name that no earlier cell defines."""
    remaining = list(cells(page))
    defined: set[str] = set()
    for number, line in lines_outside_code(page.lines):
        while remaining and remaining[0].line < number:
            defined |= remaining.pop(0).names()
        for match in _REFERENCE.finditer(line):
            if match[1] not in defined:
                yield Finding(
                    line=number,
                    code="inline_ref_before_definition",
                    message=(
                        f"`{match[1]}` referenced inline before its defining Python cell "
                        f"({match[0]})"
                    ),
                    context=match[0],
                )


CHECK = Check(
    group="code",
    name="inline-order",
    report_name="inline-order",
    description="Inline {python} references defined before use",
    find=find,
    note="inline {python} references must not appear before their defining cell",
)
