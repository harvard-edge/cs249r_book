r"""A reference to a numbered callout follows its noun, because it prints only a number.

Bad: ``as \ref{nbk-x} shows``. Good: ``as napkin math \ref{nbk-x} shows``.

A number alone is fine in a table column, and in a list after the first reference:
``principles \ref{pri-a} and \ref{pri-b}``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.refs.callouts import NOUNS

_REFERENCE = re.compile(rf"\\ref\{{({'|'.join(NOUNS)})-[^}}]+\}}")
_CODE_BLOCK = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
_INDEX_TAG = re.compile(r"\\index\{[^{}]*\}")
_TABLE_CELL = re.compile(r"\|[^|\n]*\|?\s*|.*\|\s*\**")
_LIST = re.compile(r"\\ref\{[^}]+\}\s*(?:,|and|or|, and)\s*$")


def find(page: Page) -> Iterator[Finding]:
    """Report each callout reference with no noun before it."""
    text = _CODE_BLOCK.sub(lambda block: re.sub(r"[^\n]", " ", block[0]), page.text)
    for match in _REFERENCE.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        before = _INDEX_TAG.sub("", text[max(0, match.start() - 160) : match.start()])[-60:]
        if (
            _TABLE_CELL.fullmatch(text[line_start : match.start()])
            or _LIST.search(before)
            or re.search(rf"(?i)(?:{NOUNS[match[1]]})[\s~]*(?:(?<!\w)\(\s*)?$", before)
        ):
            continue
        yield Finding(
            line=text.count("\n", 0, match.start()) + 1,
            code="callout-ref-noun",
            message=f"{match[0]} prints a bare number; put its noun directly before it",
            context=text[max(0, match.start() - 60) : match.end()].replace("\n", " "),
        )


CHECK = Check(
    group="refs",
    name="callout-ref-noun",
    report_name="callout-ref-noun",
    description="Custom callout references carry their noun",
    find=find,
    note="\\ref{} to a custom callout prints a bare number; a noun must precede it",
)
