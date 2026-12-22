"""Every labeled code listing has a caption.

Bad: ``::: {#lst-train}``. Good: ``::: {#lst-train lst-cap="**Training loop**: ..."}``.
Older violations are listed in ``captions_baseline.json``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.captions import UNCAPTIONED_PAGES
from binder.topics.check import Check, Finding, Page

_LISTING = re.compile(r"^:::+\s*\{[^}]*#(lst-[\w-]+)")
_CAPTION = re.compile(r'lst-cap\s*=\s*"')


def find(page: Page) -> Iterator[Finding]:
    """Report each listing with no ``lst-cap`` on its opening line or the next two."""
    lines = page.lines
    for index, line in enumerate(lines):
        match = _LISTING.search(line)
        if not match or _CAPTION.search("\n".join(lines[index:index + 3])):
            continue
        label = match[1]
        yield Finding(
            line=index + 1,
            code="listing_missing_caption",
            message=(
                f'Listing {label} has no lst-cap="..." attribute. Add a bold caption '
                f"so the listing can be cross-referenced with `@{label}` in prose."
            ),
            context=line.strip()[:120],
        )


CHECK = Check(
    group="listings",
    name="caption-required",
    report_name="listing-caption-required",
    description=(
        '#lst- listing divs must carry lst-cap="..." so the listing can be '
        "captioned and cross-referenced"
    ),
    find=find,
    note="any #lst- listing must carry lst-cap=...",
    skip=UNCAPTIONED_PAGES,
    baseline="listing_caption_required",
)
