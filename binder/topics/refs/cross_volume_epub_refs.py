"""A volume refers only to its own labels.

Each volume is built alone, so a reference into another volume prints as an error. The
check needs all the volumes, and finds nothing when run on one of them.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterator, Optional, Sequence

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_VOLUME = re.compile(r"(?:^|/)(vol\d)/")
_LABEL = re.compile(r"\{#([a-zA-Z0-9_-]+)")
_REFERENCE = re.compile(r"@((?:sec|tbl|fig|eq|lst)-[a-zA-Z0-9_-]+)", re.IGNORECASE)


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each reference to a label that only another volume defines."""
    labels: dict[str, set[str]] = defaultdict(set)
    for page in pages:
        if volume := _volume(page):
            labels[volume].update(label.lower() for label in _LABEL.findall(page.text))
    for page in pages:
        volume = _volume(page)
        for number, line in lines_outside_code(page.lines) if volume else ():
            if line.strip().startswith(("#|", ":::", "|")):
                continue
            for match in _REFERENCE.finditer(line):
                label = match[1].lower()
                others = [other for other in sorted(labels) if label in labels[other]]
                if others and volume not in others:
                    yield page, _finding(number, line, match[0], volume, others)


def _volume(page: Page) -> Optional[str]:
    """Return the folder of the page's volume, such as ``vol1``."""
    match = _VOLUME.search(page.path)
    return match[1] if match else None


def _finding(number: int, line: str, reference: str, volume: str, others: list[str]) -> Finding:
    """Report one reference and the volumes that define its label."""
    here = f"Volume {volume[3:]}"
    there = "/".join(f"Volume {other[3:]}" for other in others)
    return Finding(
        line=number,
        code="cross_volume_epub_ref",
        message=(
            f"Cross-volume reference '{reference}' in {here} points to a {there} target "
            f"missing from {here} TOC -- use a {here} target ID to prevent broken EPUB links"
        ),
        context=line.strip()[:100],
    )


CHECK = Check(
    group="refs",
    name="cross-volume-epub-refs",
    report_name="cross-volume-epub-refs",
    description="Flag cross-volume references that break single-volume EPUB builds",
    find_across=find_across,
    note="no reference to a label that only another volume defines",
)
