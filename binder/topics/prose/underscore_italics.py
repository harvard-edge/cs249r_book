"""Italics use asterisks.

Bad: ``a _statistical_ claim``. Good: ``a *statistical* claim``.

Underscores are kept for the question that opens a chapter's Purpose section,
which is a whole line such as ``_Why does memory bind first?_``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import paragraph_lines

_ITALIC = re.compile(r"(?<![\w\\{*])_([A-Za-z][^_\n]{2,}?)_(?![\w}*])")


def find(page: Page) -> Iterator[Finding]:
    """Report each phrase in underscores, apart from the Purpose question."""
    for number, prose, line in paragraph_lines(page):
        text = line.strip()
        if text.startswith("_") and text.endswith(("_", "_?")) and "?" in text:
            continue
        for match in _ITALIC.finditer(prose):
            if match[1].strip() == match[1]:
                yield Finding(
                    number,
                    "underscore_italics",
                    f"`{match[0][:60]}` uses underscore italics. Body prose uses asterisks "
                    f"(*{match[1][:40]}*); underscores are reserved for the Purpose hook question.",
                    context=text[:140],
                )


CHECK = Check(
    group="prose",
    name="underscore-italics",
    report_name="underscore-italics",
    description="Italics use asterisks, except the Purpose question",
    find=find,
    note="underscores are reserved for the Purpose hook",
)
