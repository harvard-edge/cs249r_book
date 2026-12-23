"""A section does not refer the reader to itself.

Bad, inside the section labeled ``{#sec-memory}``: ``@sec-memory explains why.``

Good: ``This section explains why.``

A range such as ``@sec-memory through @sec-storage`` and a table that lists
every chapter may name the section they are in.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt

_HEADING = re.compile(r"^(#{1,6})\s+.*\{#(sec-[^\}\s]+)\}")
_REFERENCE = re.compile(r"@([Ss]ec-[a-zA-Z0-9_-]+)")
_RANGE = re.compile(r"@([Ss]ec-[a-zA-Z0-9_-]+)\s+(?:through|to)\s+@([Ss]ec-[a-zA-Z0-9_-]+)")


def find(page: Page) -> Iterator[Finding]:
    """Report each reference to a section from inside that section."""
    open_sections: list[tuple[int, str]] = []  # (heading level, label)
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        heading = _HEADING.match(text)
        if heading:
            level = len(heading[1])
            open_sections = [section for section in open_sections if section[0] < level]
            open_sections.append((level, heading[2].lower()))
            continue
        if text.startswith(("#", "//", "|", ": ")):  # headings, comments, and tables
            continue
        inside = {label for _, label in open_sections}
        inside -= {end.lower() for ends in _RANGE.findall(text) for end in ends}
        for match in _REFERENCE.finditer(text):
            if match[1].lower() in inside:
                yield Finding(
                    number,
                    "mitpress_self_referential_xref",
                    f'Avoid self-referential section cross-reference "{match[0]}" '
                    "within its own section scope",
                    context=excerpt(text, *match.span(), before=15, after=15),
                    suggestion=f"Remove self-referential '{match[0]}' or refer to current "
                    "section directly ('this section')",
                    severity="warning",
                )


CHECK = Check(
    group="prose",
    name="self-referential-xref",
    report_name="mitpress-self-referential-xref",
    description="No self-referential @sec- cross-references within their own section scope",
    find=find,
    note="no self-referential @sec- cross-references within their own section",
)
