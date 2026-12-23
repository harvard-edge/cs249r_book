"""Prose spells out contractions.

Bad: ``The model can't fit.`` Good: ``The model cannot fit.``

Quoted speech keeps its contractions. Table rows are not checked.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt

_FULL_FORMS = {
    "can't": "cannot", "don't": "do not", "it's": "it is", "we'll": "we will",
    "won't": "will not", "hasn't": "has not", "haven't": "have not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "doesn't": "does not", "didn't": "did not",
    "wouldn't": "would not", "couldn't": "could not", "shouldn't": "should not",
    "that's": "that is", "there's": "there is", "here's": "here is",
    "what's": "what is", "you're": "you are", "we're": "we are",
    "they're": "they are", "they've": "they have", "let's": "let us",
    "who's": "who is",
}  # fmt: skip
_CONTRACTION = re.compile(r"\b(?:" + "|".join(_FULL_FORMS) + r")\b", re.IGNORECASE)
_CODE_OR_QUOTE = re.compile(r'`[^`]*`|"[^"]*"|“[^”]*”')


def find(page: Page) -> Iterator[Finding]:
    """Report each contraction outside code, quotes, and tables."""
    for number, line in lines_outside_code(page.lines):
        if line.lstrip().startswith(("|", "<!--")):
            continue
        prose = _CODE_OR_QUOTE.sub("", line)
        for match in _CONTRACTION.finditer(prose):
            full = _FULL_FORMS[match[0].lower()]
            if match[0][0].isupper():
                full = full[0].upper() + full[1:]
            yield Finding(
                number,
                "contractions",
                f"Contractions forbidden in body prose (§10.11): '{match[0]}' → '{full}'.",
                context=excerpt(prose, *match.span(), before=2, after=2),
                suggestion=f"{match[0]} → {full}",
                severity="warning",
            )


CHECK = Check(
    group="prose",
    name="contractions",
    report_name="contractions",
    description="No contractions in body prose (book-prose.md)",
    find=find,
    note='no "can\'t", "it\'s" in body prose',
)
