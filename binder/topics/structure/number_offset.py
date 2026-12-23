"""A chapter's ``number-offset`` matches its folder.

Bad: ``number-offset: [4]`` in ``03_training/``, which prints "Chapter 5".
Good: ``number-offset: [2]``, one less than the folder's number.

Chapters were renumbered twice in 2026 without this setting, and printed wrong numbers.
"""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.structure.markdown import front_matter

_OFFSET = re.compile(r"\s*number-offset:\s*\[\s*(\d+)\s*\]\s*")


def find(page: Page) -> Iterator[Finding]:
    """Report a chapter whose setting prints a number other than its folder's."""
    path = PurePath(page.path)
    folder = re.match(r"(\d\d)_", path.parent.name)
    if not folder or path.stem != path.parent.name:
        return
    chapter = int(folder[1])
    for number, line in front_matter(page):
        match = _OFFSET.fullmatch(line)
        if match and int(match[1]) != chapter - 1:
            yield Finding(
                line=number,
                code="number_offset_mismatch",
                message=(
                    f"number-offset [{match[1]}] prints chapter {int(match[1]) + 1}, "
                    f"but the folder is chapter {chapter}"
                ),
                context=line.strip(),
                suggestion=f"number-offset: [{chapter - 1}]",
            )


CHECK = Check(
    group="structure",
    name="number-offset",
    report_name="number-offset",
    description="A chapter's number-offset matches its folder",
    find=find,
    note="a chapter's number-offset matches its NN_ folder",
)
