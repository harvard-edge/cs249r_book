r"""A price is written ``\$`{python} ...` ``, with the backtick after the dollar sign.

Bad, because it prints as literal text:

    \${python} Cost.total_str`

Good:

    \$`{python} Cost.total_str`
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.protected_contexts import LineWalker
from binder.topics.check import Check, Finding, Page

_COLLISION = re.compile(r"(?<!`)\\\$\{python\}")


def find(page: Page) -> Iterator[Finding]:
    r"""Report ``\${python}`` in prose."""
    for line, state, number in LineWalker(page.text):
        if state.hidden:
            continue
        for match in _COLLISION.finditer(line):
            yield Finding(
                line=number,
                code="python_dollar_collision",
                message=r"\${python} prints as literal text; the backtick goes after \$",
                context=line[max(0, match.start() - 10) : match.end() + 20].strip(),
                suggestion=r"\${python} x_str` → \$`{python} x_str`",
            )


CHECK = Check(
    group="code",
    name="python-dollar-collision",
    report_name="python-dollar-collision",
    description=r"\${python} collision detector (prevents silent render failure)",
    find=find,
    note=r"\${python} collision: an escaped dollar silently kills the inline expression",
)
