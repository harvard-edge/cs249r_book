"""An index entry sits outside bold, inline code, and headings.

Bad: ``**\\index{Cache}cache**``. Good: ``**cache**\\index{Cache}``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.index.markdown import UNINDEXED_PAGES

_BOLD = re.compile(r"\*\*[^*\n]+?\*\*")
_BACKTICK = re.compile(r"(?<!`)`(?!`)")


def find(page: Page) -> Iterator[Finding]:
    """Report each misplaced entry, at most once per line and kind."""
    for number, line in lines_outside_code(page.lines):
        text = line.lstrip()
        if "\\index{" not in line or text.startswith(":::"):
            continue
        if text.startswith("#") and not text.startswith("# │"):
            yield Finding(number, "V4_heading", "\\index{} on heading line")
            continue
        if any(_opens_bold(line[: m.start()]) for m in re.finditer(r"\*\*\\index\{", line)):
            yield Finding(number, "V1_inside_opening_bold", "\\index{} inside opening **")
        if any(
            len(_BACKTICK.findall(line[: m.start()])) % 2
            for m in re.finditer(r"\\index\{", line)
        ):
            yield Finding(number, "V3_inside_code", "\\index{} inside code span")


def _opens_bold(before: str) -> bool:
    """True when a ``**`` that follows ``before`` starts a bold span instead of ending one."""
    pairs = list(_BOLD.finditer(before))
    rest = before[pairs[-1].end():] if pairs else before
    return rest.count("**") % 2 == 0


CHECK = Check(
    group="index",
    name="tag-placement",
    report_name="index-tag-placement",
    description="\\index{} forbidden placement (bold/code/headings)",
    find=find,
    note="\\index{} not inside **bold**, *italic*, `code`, or headings",
    skip=UNINDEXED_PAGES,
)
