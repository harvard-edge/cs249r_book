r"""Four quantities of the iron law are not written as bare letters.

Bad: ``$D/B$`` in a sentence about network bandwidth, where B could also be a batch size.
Good: ``$\DataVolume/\LinkBandwidth$``.

``strict`` rejects every raw letter. This older check says which quantity a letter in
Volume I or II probably stands for, judging by the words on the lines around it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.notation.markdown import NOTATION_PAGE, chapter_math
from binder.topics.notation.symbols import GUIDE

_BANDWIDTH = r"\b(bandwidth|bytes/s|GB/s|TB/s|Gbps|link|throughput|network)\b"
_PARAMETERS = (
    r"\b(parameters?|params?|weights?|probability|distribution|model size|scaling laws?"
    r"|chinchilla|hoffmann|kaplan)\b"
)


@dataclass(frozen=True)
class _Letter:
    """When a bare letter in math probably stands for a quantity with its own symbol.

    ``near`` and ``not_near`` are words on the same line or the lines beside it. ``fine``
    is LaTeX that shows the letter means something else.
    """

    letter: str
    meaning: str
    symbol: str
    near: str
    not_near: str = r"(?!)"
    fine: str = r"(?!)"


_LETTERS = (
    _Letter("B", "bandwidth", r"\text{BW}", _BANDWIDTH, r"\b(batch|reserve)\b", r"\\text\{BW\}"),
    _Letter(
        "D",
        "bytes moved",
        r"D_{\text{vol}}",
        r"\b(bytes?|traffic|memory|I/O|moved)\b",
        fine=r"D_\{\\text\{vol\}\}",
    ),
    _Letter(
        "P",
        "peak rate",
        r"R_{\text{peak}}",
        r"\b(peak|FLOP/s|roofline|rate|throughput)\b|\bTFLOP",
        _PARAMETERS,
        r"R_\{\\text\{peak\}\}|P[_^(]",
    ),
    _Letter(
        "L",
        "latency",
        r"L_{\text{lat}}",
        r"\b(latency|RTT|ms|seconds?)\b",
        fine=r"L_\{\\text\{[^}]+\}\}|\\mathcal\{L\}",
    ),
)


def find(page: Page) -> Iterator[Finding]:
    """Report each letter that probably stands for one of the four quantities."""
    for math in chapter_math(page.text):
        latex = re.sub(r"\s+", "", math.text).replace(r"\mathrm{", r"\text{")
        if r"\cap" in latex:  # sets, as in "D ∩ M"
            continue
        words = "\n".join(page.lines[max(0, math.line - 2) : math.line + 1])
        for rule in _LETTERS:
            if _stands_for(rule, latex, words):
                yield Finding(
                    line=math.line,
                    code="notation-consistency",
                    message=(
                        f"{rule.letter} probably means {rule.meaning} here; "
                        f"the book writes {rule.symbol}."
                    ),
                    context=page.lines[math.line - 1].strip()[:160],
                )


def _stands_for(rule: _Letter, latex: str, words: str) -> bool:
    """Return True if the letter is in the math and the words around it fit the quantity."""

    def near(pattern: str) -> bool:
        return bool(re.search(pattern, words, re.IGNORECASE))

    # Not part of a command or a word, a subscript, or a matrix in bold.
    bare = rf"(?<![A-Za-z\\_])(?<!\\mathbf\{{)(?<!\\boldsymbol\{{){rule.letter}(?![A-Za-z])"
    if not re.search(bare, latex) or re.search(rule.fine, latex):
        return False
    if not near(rule.near) or near(rule.not_near):
        return False
    if rule.letter == "B":  # a batch size is not divided or given per second
        return r"\frac" in latex or near(r"/s\b")
    if rule.letter == "D":  # bytes are divided by a bandwidth; a dataset is not
        return (r"\frac" in latex or "/" in latex) and (r"\text{BW}" in latex or near(_BANDWIDTH))
    return True


CHECK = Check(
    group="notation",
    name="consistency",
    report_name="notation-consistency",
    description="Bandwidth, bytes moved, peak rate, and latency are not bare letters",
    find=find,
    note="bandwidth, bytes moved, peak rate, and latency are not bare letters",
    guide=GUIDE,
    skip=("/vol3/", "/vol4/", f"/{NOTATION_PAGE}", "/_notation_", "/shared/", "/_build/"),
)
