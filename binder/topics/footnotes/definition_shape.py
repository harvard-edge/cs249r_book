r"""A footnote definition opens with a bold term and a colon.

Good::

    [^fn-a]: **Term**: Explanation.
    [^fn-a]: **Term**\index{Term}: Explanation.
    [^fn-a]: **Term** (gloss): Explanation.

Bad: ``[^fn-a]: Explanation.`` and ``[^fn-a]: @sec-x explains this.``
An ``[offset=5mm]`` before the term is allowed.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_DEFINITION = re.compile(r"^\[\^(fn-[a-z0-9-]+)\]:\s*(?:\[offset=[^\]]+\]\s*)?(.*)$")
# An index entry may hold one nested pair of braces: \index{FAISS|see{Facebook AI}}.
_INDEX = r"\\index\{(?:[^{}]|\{[^{}]*\})+\}"
_OPENING = re.compile(rf"^\*\*.+?\*\*(?::|\s*(?:{_INDEX}\s*)+:|(?:{_INDEX}\s*)*\s*\([^)]*\):)")


def find(page: Page) -> Iterator[Finding]:
    """Report each definition, outside code blocks, with a different opening."""
    in_code = False
    for number, line in enumerate(page.lines, 1):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        match = _DEFINITION.match(line)
        if in_code or not match or _OPENING.match(match[2]):
            continue
        yield Finding(
            line=number,
            code="footnote_definition_shape",
            message=(
                f"Footnote [^{match[1]}] does not match canonical opener "
                r"(**Term**:, **Term**\index{}:, or **Term** (gloss):). "
                "See book-prose.md §5 Canonical definition-line shapes."
            ),
            context=line.strip()[:140],
        )


CHECK = Check(
    group="footnotes",
    name="definition-shape",
    report_name="footnote-definition-shape",
    description="Footnote definitions use bold head + colon per book-prose §5 (S1–S5)",
    find=find,
    note="bold head + colon per book-prose §5 (shapes S1–S5)",
    default=False,
)
