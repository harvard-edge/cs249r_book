"""An index entry never sits in Python code, math, or an attribute string.

Bad::

    ![](a.svg){fig-cap="The memory wall\\index{Memory wall}"}

LaTeX does not index code, an entry inside math breaks the index key, and
captions and titles are copied as plain text into HTML and EPUB, where readers
would see the raw command. Good: the entry follows the term in a paragraph.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_TAG = "\\index{"
_FENCE = re.compile(r"^```(.*)$")
_ATTRIBUTES = ("fig-cap", "fig-alt", "tbl-cap", "tbl-alt", "lst-cap", "title")
_BLOCK_MATH = re.compile(r"\$\$(.+?)\$\$", re.S)
_INLINE_MATH = re.compile(r"(?<!\$)\$(?!\$)([^\$\n]{1,400})\$(?!\$)")
_IN_CODE = "Python code fence: LaTeX never indexes code; relocate tag to body prose"
_IN_ATTRIBUTE = (
    "attribute string: leaks as literal text into HTML title tooltip / PDF bookmark; "
    "relocate to body prose"
)
_IN_MATH = "\\index{} inside math corrupts makeindex key; relocate to body prose"


def find(page: Page) -> Iterator[Finding]:
    """Report each entry in code, an attribute string, or math."""
    lines = page.text.split("\n")
    yield from _in_code_and_attributes(lines)
    for match in _BLOCK_MATH.finditer(page.text):
        if _TAG in match[1]:
            number = page.text.count("\n", 0, match.start()) + 1
            yield _finding(number, match[0].replace("\n", " "), f"$$..$$ math block: {_IN_MATH}")
    for number, line in enumerate(lines, 1):
        for match in _INLINE_MATH.finditer(line):
            if _TAG in match[1]:
                yield _finding(number, line, f"$..$ inline math: {_IN_MATH}")


def _in_code_and_attributes(lines: list[str]) -> Iterator[Finding]:
    """Yield entries in Python blocks and, outside every code block, in attributes."""
    fence = ""  # the language of the open code block
    for number, line in enumerate(lines, 1):
        opening = _FENCE.match(line.strip())
        if opening:
            # Outside a block, a bare ``` is a stray closing fence, not an opening one.
            fence = "" if fence else opening[1].strip().lower()
        elif fence:
            if "python" in fence and _TAG in line:
                yield _finding(number, line, _IN_CODE)
        else:
            for name in _ATTRIBUTES:
                value = re.search(rf'{name}="([^"]*)"', line)
                if value and _TAG in value[1]:
                    yield _finding(number, line, f"{name}= {_IN_ATTRIBUTE}")


def _finding(number: int, context: str, message: str) -> Finding:
    """Build a finding; every one shares the same code."""
    return Finding(number, "index-placement", f"\\index{{}} in {message}", context=context[:160])


CHECK = Check(
    group="index",
    name="forbidden-contexts",
    report_name="index-placement-contexts",
    description="\\index{} forbidden contexts (code / math / attribute strings)",
    find=find,
    note="\\index{} not inside code / math / attribute strings",
)
