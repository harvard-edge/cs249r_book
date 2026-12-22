"""No two pages define the same footnote ID.

Bad: ``[^fn-memory-wall-origin]:`` in two chapters. Good: a different last word
in each, such as ``fn-memory-wall-training``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterator, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.footnotes.markdown import line_of_definition

_DEFINITION = re.compile(r"^\[\^(fn-[^\]]+)\]:\s*(.+?)(?=\n\n|\n\[\^|\Z)", re.S | re.M)


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report every definition of an ID that is defined more than once."""
    definitions: dict[str, list[tuple[Page, str]]] = defaultdict(list)
    for page in pages:
        for match in _DEFINITION.finditer(page.text):
            definitions[match[1]].append((page, " ".join(match[2].split())))
    for footnote, places in definitions.items():
        if len(places) == 1:
            continue
        for page, body in places:
            yield page, Finding(
                line=line_of_definition(page.text, footnote),
                code="cross_chapter_footnote",
                message=f"Footnote [^{footnote}] also defined in {len(places) - 1} other file(s)",
                context=body[:80],
                suggestion=(
                    f"Rename footnote ID '[^{footnote}]' to be distinct to this chapter "
                    f"(e.g. '[^{footnote}-<topic>]')"
                ),
                severity="warning",
            )


CHECK = Check(
    group="footnotes",
    name="cross-chapter",
    report_name="cross-chapter-footnotes",
    description="Detect duplicate footnote IDs across chapters",
    find_across=find_across,
    default=False,
)
