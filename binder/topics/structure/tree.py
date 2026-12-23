"""Every volume has a notation page.

Opt-in, for releases: it looks for ``books/volN/frontmatter/notation.qmd``.
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.topics.check import Check, Finding, Page

_VOLUME = re.compile(r"(?:^|/)(vol\d+)/")


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report volumes without a notation page."""
    volumes = {match[1]: page for page in pages if (match := _VOLUME.search(page.path))}
    for volume, page in volumes.items():
        path = f"{volume}/frontmatter/notation.qmd"
        if not (page.root / path).is_file():
            message = f"Required file missing: {path}"
            yield Page(path, ""), Finding(line=0, code="content-tree", message=message)


CHECK = Check(
    group="content",
    name="tree",
    report_name="content-tree",
    description="Every volume has a notation page",
    find_across=find_across,
    note="every volume has frontmatter/notation.qmd",
    default=False,
)
