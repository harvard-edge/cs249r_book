"""A footnote definition starts with a capital letter.

Bad: ``[^fn-a]: **memory wall**: ...``. Good: ``[^fn-a]: **Memory Wall**: ...``.

Names that are lowercase on purpose, such as gRPC, go in
``footnote_allowlist.yaml`` (``lowercase_start_ok``). A definition that opens with
math, code, or a digit is not checked.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.footnotes.markdown import (
    ALLOWLIST_FILE,
    allowed_lowercase_start_ids as allowed_ids,
)

_DEFINITION = re.compile(r"^\[\^([A-Za-z0-9_:.\-]+)\]:\s+(?:\*\*\s*)?(\S)")


def find(page: Page) -> Iterator[Finding]:
    """Report each definition whose first character is a lowercase letter."""
    for number, line in enumerate(page.lines, 1):
        match = _DEFINITION.match(line)
        if (
            match
            and match[2].isalpha()
            and match[2].islower()
            and match[1] not in allowed_ids()
        ):
            yield Finding(
                line=number,
                code="footnote_lowercase_first_letter",
                message=(
                    f"Footnote opens with lowercase {match[2]!r}; capitalize, or add the id to "
                    f"books/config/binder/rules/{ALLOWLIST_FILE} "
                    "if the lowercase is canonical (brand/math/SI)"
                ),
                context=line if len(line) <= 160 else line[:157] + "...",
            )


CHECK = Check(
    group="footnotes",
    name="capitalization",
    report_name="footnote_capitalization",
    description="Footnote definitions must begin with a capital letter",
    find=find,
    rule_file=ALLOWLIST_FILE,
)
