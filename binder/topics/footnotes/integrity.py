"""Every footnote marker has exactly one definition, and every definition is used.

Bad: ``[^fn-a]`` with no ``[^fn-a]:`` line, two ``[^fn-a]:`` lines, or a
definition directly under a paragraph::

    Some text.[^fn-a]
    [^fn-a]: **Term**: Pandoc reads this as more of the paragraph.

Good: one definition, with a blank line above it.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.footnotes.markdown import line_of_definition

_REFERENCE = re.compile(r"\[\^([^]]+)\]")
_DEFINITION_START = re.compile(r"^\[\^([^]]+)\]:")
_DEFINITION = re.compile(r"^\[\^([^]]+)\]:\s*(.+)$", re.M)


def find(page: Page) -> Iterator[Finding]:
    """Report markers and definitions that do not match one to one."""
    defined = {match[1] for match in _DEFINITION.finditer(page.text)}
    used = _first_uses(page.lines)
    for footnote in sorted(used.keys() - defined):
        yield Finding(
            line=used[footnote],
            code="undefined_footnote_ref",
            message=f"Undefined footnote reference: [^{footnote}]",
            context=f"[^{footnote}]",
        )
    for footnote in sorted(defined - used.keys()):
        yield Finding(
            line=line_of_definition(page.text, footnote),
            code="unused_footnote_def",
            message=f"Unused footnote definition: [^{footnote}]",
            context=f"[^{footnote}]:",
            severity="warning",
        )
    starts = [_DEFINITION_START.match(line) for line in page.lines]
    for footnote, count in Counter(match[1] for match in starts if match).items():
        if count > 1:
            yield Finding(
                line=line_of_definition(page.text, footnote),
                code="duplicate_footnote_def",
                message=f"Duplicate footnote definition ({count}x): [^{footnote}]",
                context=f"[^{footnote}]:",
            )
    for index, match in enumerate(starts):
        above = page.lines[index - 1].strip() if index else ""
        if match and above:
            yield Finding(
                line=index + 1,
                code="footnote_missing_blank_line",
                message=(
                    f"Footnote definition [^{match[1]}] has no blank line before it — "
                    "Pandoc will not parse it as a footnote"
                ),
                context=f"prev: {above[:60]}",
            )


def _first_uses(lines: list[str]) -> dict[str, int]:
    """Return the first line that uses each footnote, not counting its own definition."""
    uses: dict[str, int] = {}
    for number, line in enumerate(lines, 1):
        definition = _DEFINITION.match(line)
        for match in _REFERENCE.finditer(line):
            if not definition or definition[1] != match[1]:
                uses.setdefault(match[1], number)
    return uses


CHECK = Check(
    group="footnotes",
    name="integrity",
    report_name="footnote-refs",
    description="Validate footnote references and definitions",
    find=find,
)
