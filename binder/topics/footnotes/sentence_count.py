"""A footnote has at most three sentences. Longer notes belong in the text."""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_LIMIT = 3
_DEFINITION = re.compile(r"^\[\^(fn-[a-z0-9-]+)\]:\s*(.+)$")
_MATH = re.compile(r"\$[^$]+\$")
_INDEX = re.compile(r"\\index\{[^}]+\}")
_ABBREVIATIONS = (
    "e.g. i.e. vs. v. co. etc. al. ref. fig. tab. lst. eq. sec. appdx. no. vol. p. pp. dr. "
    "prof. approx. inc. corp. ltd. h. t. e. c. j. m. a. s."
).split()
# A dot that does not end a sentence. Known gap: the one-letter entries also match
# the end of a word, so "costs. The" is not counted as a break and some notes with
# more than three sentences pass.
_INNER_DOT = re.compile(
    "|".join(re.escape(short) for short in _ABBREVIATIONS) + r"|\d\.(?=\d)", re.I
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\"'`])")


def find(page: Page) -> Iterator[Finding]:
    """Report each definition with more than three sentences."""
    for number, line in enumerate(page.lines, 1):
        match = _DEFINITION.match(line.strip())
        if not match:
            continue
        count = _sentences(match[2])
        if count > _LIMIT:
            yield Finding(
                line=number,
                code="footnote_sentence_count_exceeded",
                message=(
                    f"Footnote '[^{match[1]}]' has {count} sentences (max allowed is {_LIMIT} "
                    f"under Gate 4). Consolidate definitions to <= {_LIMIT} sentences."
                ),
                context=line.strip()[:100],
            )


def _sentences(body: str) -> int:
    """Count sentences, ignoring dots in math, index entries, and abbreviations."""
    text = _INDEX.sub("", _MATH.sub("MATH", body))
    text = _INNER_DOT.sub(lambda match: match[0].replace(".", "DOT"), text)
    return sum(1 for part in _SENTENCE_BREAK.split(text) if part.strip())


CHECK = Check(
    group="footnotes",
    name="sentence-count",
    report_name="footnote-sentence-count",
    description="Enforce maximum 3 sentences per footnote definition (Litmus Gate 4)",
    find=find,
    note="enforce <= 3 sentences per footnote definition (Litmus Gate 4)",
)
