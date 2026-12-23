"""Every local image that a page shows exists on disk.

Covers ``![](path)`` and ``<img src="path">`` with any type of file. Code blocks and
lines that start a comment are not read.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.figures.markdown import NOT_A_FILE, image_file

_SOURCES = (
    ("Image file", re.compile(r"!\[.*?\]\(([^)]+)\)")),
    ("HTML img src", re.compile(r"<img\s+[^>]*src=[\"']([^\"']+)[\"']")),
)


def find(page: Page) -> Iterator[Finding]:
    """Report each image whose file does not exist."""
    in_code = False
    for number, line in enumerate(page.lines, 1):
        text = line.strip()
        if text.startswith("```"):
            in_code = not in_code
            continue
        if in_code or text.startswith(("#|", "<!--")):
            continue
        for kind, pattern in _SOURCES:
            for match in pattern.finditer(line):
                source = match[1].strip()
                if source.startswith(NOT_A_FILE):
                    continue
                source = source.split()[0].strip("\"'")  # drop a title after the path
                if not image_file(page, source).exists():
                    yield Finding(
                        line=number,
                        code="missing_image_file",
                        message=f"{kind} '{source}' does not exist on disk",
                        context=text[:100],
                    )


CHECK = Check(
    group="images",
    name="missing",
    report_name="missing-image-files",
    description="Flag local image file references that do not exist on disk",
    find=find,
    note="every local image referenced in QMD must exist on disk",
)
