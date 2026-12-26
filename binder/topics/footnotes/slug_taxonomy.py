"""A footnote ID is ``fn-`` and three words.

Bad: ``fn-memory-wall``. Good: ``fn-memory-wall-origin``.
Older IDs are listed in ``footnote_allowlist.yaml`` (``legacy_slug_ok``).
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.footnotes.markdown import (
    ALLOWLIST_FILE,
    allowed_legacy_slug_ids as allowed_ids,
)

_MARKER = re.compile(r"\[\^(fn-[a-z0-9-]+)\]")


def find(page: Page) -> Iterator[Finding]:
    """Report each marker or definition whose ID does not have three words."""
    for number, line in enumerate(page.lines, 1):
        for match in _MARKER.finditer(line):
            words = match[1].split("-")[1:]
            if len(words) == 3 or match[1] in allowed_ids():
                continue
            yield Finding(
                line=number,
                code="footnote_slug_taxonomy",
                message=(
                    f"Footnote [^{match[1]}] has {len(words)} concept tokens "
                    f"({'/'.join(words)}); must follow canonical 3-token "
                    "fn-word1-word2-word3 taxonomy"
                ),
                context=line.strip()[:100],
                severity="warning",
            )


CHECK = Check(
    group="footnotes",
    name="slug-taxonomy",
    report_name="footnote-slug-taxonomy",
    description="Footnote IDs must follow canonical 3-token / 2-hyphen fn-topic-slug format",
    find=find,
    note="canonical 3-token / 2-hyphen fn-topic-slug format",
    rule_file=ALLOWLIST_FILE,
)
