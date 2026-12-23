"""A blank line separates a bold lead-in from the list after it.

Bad::

    **Step 2**: Add the support power.
    - Facility PUE: 1.12

Pandoc reads both lines as one paragraph and prints the dash. Good: put a blank
line before the list.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_BOLD = re.compile(r"(?<!\\)\*\*[^*\n]+\*\*")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]\s+\S|\d+[.)]\s+\S)")
_NOT_A_PARAGRAPH = ("#", "%%|", "|", ":::", "<!--")


def find(page: Page) -> Iterator[Finding]:
    """Report each list that directly follows a paragraph line with bold text."""
    in_front_matter = page.text.partition("\n")[0].strip() == "---"
    in_code = False
    for number, (line, following) in enumerate(zip(page.lines, page.lines[1:]), 1):
        if in_front_matter:
            in_front_matter = number == 1 or line.strip() != "---"
        elif _FENCE.match(line):
            in_code = not in_code
        elif not in_code and _LIST_ITEM.match(following) and _is_bold_paragraph(line):
            lead_in, item = line.strip(), following.strip()
            yield Finding(
                line=number + 1,
                code="bold_leadin_list_spacing",
                message=(
                    "Bold lead-in paragraph is immediately followed by a list item; "
                    "Pandoc may render the list marker inline."
                ),
                context=f"{lead_in} / {item}"[:160],
                suggestion=f"{lead_in}\n{item} -> {lead_in}\n\n{item}",
            )


def _is_bold_paragraph(line: str) -> bool:
    """True for a line of running text that contains ``**bold**``."""
    if _LIST_ITEM.match(line) or line.strip().startswith(_NOT_A_PARAGRAPH):
        return False
    return _BOLD.search(line) is not None


CHECK = Check(
    group="markup",
    name="list-spacing",
    report_name="markdown-list-spacing",
    description="Check bold lead-in paragraphs before Markdown lists",
    find=find,
    note="blank line required between bold lead-in paragraphs and lists",
)
