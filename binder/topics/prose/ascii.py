"""List the characters outside plain ASCII.

Found: ``naïve``, ``“quoted”``, ``5–10``.

Most of them are correct, so this check is opt-in. Use it to look for characters
pasted in by accident.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt

_NON_ASCII = re.compile(r"[^\x00-\x7F]")


def find(page: Page) -> Iterator[Finding]:
    """Report each non-ASCII character outside code, LaTeX, and comments."""
    for number, line in lines_outside_code(page.lines):
        if line.lstrip().startswith(("\\", "<!--")):
            continue
        for match in _NON_ASCII.finditer(line):
            yield Finding(
                number,
                "non_ascii",
                f"Non-ASCII character '{match[0]}' (U+{ord(match[0]):04X})",
                context=excerpt(line, match.start(), match.start()),
                severity="warning",
            )


CHECK = Check(
    group="prose",
    name="ascii",
    report_name="ascii",
    description="Detect non-ASCII characters in QMD files",
    find=find,
    default=False,
)
