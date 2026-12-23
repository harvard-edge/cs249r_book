r"""Every reference prints as a number.

Quarto and LaTeX finish without an error when a reference has no target. The reader then
sees one of these::

    ?@fig-missing        Quarto did not find the label
    @sec-missing         Quarto did not treat the text as a reference
    Figure ??            LaTeX did not find the label

This is part of ``check pdf --scope verify``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterator

from binder.topics.check import Finding
from binder.topics.pdf.built import counted

_LABEL = r"(?:sec|fig|tbl|eq|lst|algo?)-[\w.-]+"
_RULES = (
    (
        "unresolved-crossref",
        re.compile(rf"\?@{_LABEL}"),
        "{} appears in PDF text (Quarto cross-ref did not resolve)",
    ),
    (
        "literal-crossref",
        re.compile(rf"(?<![?\w])@{_LABEL}"),
        "{} appears in PDF text (Quarto cross-ref rendered literally)",
    ),
    (
        # In the middle of a sentence, Quarto writes "figure" in lowercase.
        "undefined-latex-ref",
        re.compile(r"\b(?i:figure|table|section|equation|listing)\s+\?\?+"),
        '"{}" appears in PDF text (LaTeX reference undefined)',
    ),
)
CODES = tuple(code for code, _, _ in _RULES)


def faults(text: str) -> Iterator[Finding]:
    """Yield the references that did not become numbers."""
    for code, pattern, message in _RULES:
        for found, count in sorted(Counter(pattern.findall(text)).items()):
            yield counted(code, message.format(found), count)
