"""Images are files in the repository, not links to other websites.

Bad:  ``![](https://example.org/plot.png)``
Good: ``![](images/png/plot.png)``

A linked image can change or disappear, and the PDF cannot be built offline.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_WEB_IMAGE = re.compile(r"!\[[^\]]*\]\((https?://[^)]+)\)", re.IGNORECASE)


def find(page: Page) -> Iterator[Finding]:
    """Report each image that is loaded from the web."""
    for number, line in enumerate(page.lines, 1):
        for match in _WEB_IMAGE.finditer(line):
            yield Finding(
                line=number,
                code="external-image",
                message=f"Image is loaded from the web: {match[1].strip()}",
                context=line.strip()[:120],
                suggestion="Save the image in the chapter's images/ folder and link to that file.",
            )


CHECK = Check(
    group="images",
    name="external",
    report_name="external-images",
    description="External image URL detection",
    find=find,
    note="images are files in the repository, not web links",
)
