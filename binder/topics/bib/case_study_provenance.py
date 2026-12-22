"""Every war story ends with a ``Provenance`` line that says how its facts were checked.

Good: ``**Provenance:** NTSB report HAR-17/02, read in full.``

Opt-in: no war story has this line yet.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.citations import in_the_book
from binder.topics.bib.markdown import stories
from binder.topics.check import Check, Finding, Page

_PROVENANCE = re.compile(r"\*\*Provenance:?\*\*|^Provenance:", re.MULTILINE)


def find(page: Page) -> Iterator[Finding]:
    """Report war stories without a Provenance line."""
    for story in stories(page) if in_the_book(page.path) else ():
        if not _PROVENANCE.search(story.body):
            yield Finding(
                line=story.line,
                code="no-provenance",
                message=f"war story {story.title!r} has no Provenance line.",
                severity="warning",
            )


CHECK = Check(
    group="sources",
    name="case-study-provenance",
    report_name="case-study-provenance",
    description="Every war story has a Provenance line",
    find=find,
    note="every war story has a Provenance line",
    default=False,
)
