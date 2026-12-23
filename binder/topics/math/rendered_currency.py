r"""Built pages show prices, not markup.

Bad: a page that shows ``$$50M``, ``USD 50M``, or ``\frac``. Good: ``$50M``.
This reads built HTML, so it sees faults that the source hides.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import PurePath
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_SKIPPED_TAGS = {"script", "style", "code", "pre"}
# Tags that have no end tag.
_VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track",
    "wbr",
}
# The block of macro definitions that MathJax reads at the top of every page.
_HIDDEN = re.compile(r"(?:^|;)\s*display\s*:\s*none\b", re.I)

# (pattern, code, message, suggestion) for text outside math.
_FAULTS = (
    (
        re.compile(r"\bUSD\b"),
        "rendered_usd_literal",
        "Rendered HTML contains visible `USD`; only notation.html may define it.",
        "Use `$` in reader-facing content; keep `USD` only in the notation definition.",
    ),
    (
        re.compile(r"\$\$"),
        "rendered_double_dollar",
        "Rendered HTML contains visible `$$`, usually from combining a literal dollar sign "
        "with a formatted currency value.",
        'Remove the prose-side `$` when the LEGO value already uses `prefix="\\\\$"`.',
    ),
    (
        re.compile(r"\\(?:frac|text|times|left|right|begin|end)\b|\\\(|\\\)"),
        "rendered_raw_latex",
        "Rendered HTML contains visible raw LaTeX outside a math span.",
        "Move the expression into normal Markdown math or export a math-safe value from "
        "the LEGO cell.",
    ),
)
# Words inside math, as in "\(10K), per-task cost\)": two prices read as one formula.
_PROSE_IN_MATH = re.compile(r"\\\([^)]*\b\d[\d,]*(?:\.\d+)?[KMBT]\),\s+[A-Za-z][\w-]*")


def find(page: Page) -> Iterator[Finding]:
    """Report currency and math markup that a reader would see."""
    parser = _TextParser()
    parser.feed(page.text)
    parser.close()
    is_notation = PurePath(page.path).name == "notation.html"
    for line, text in parser.prose:
        for pattern, code, message, suggestion in _FAULTS:
            for match in pattern.finditer(text):
                context = _context(text, match)
                if match[0] == "USD" and is_notation and "U.S. dollars (USD)" in context:
                    continue
                yield Finding(line, code, message, context, suggestion)
    for line, text in parser.math:
        for match in _PROSE_IN_MATH.finditer(text):
            yield Finding(
                line=line,
                code="rendered_currency_math_span",
                message=(
                    "Rendered HTML has currency/prose-looking text inside a math span, "
                    "usually from an unescaped currency dollar."
                ),
                context=_context(text, match),
                suggestion=(
                    "Escape prose currency dollars as `\\$`, or use "
                    '`fmt(..., prefix="\\\\$")` for LEGO currency values.'
                ),
            )


def _context(text: str, match: re.Match[str]) -> str:
    """Return the words around a match on one line."""
    around = text[max(0, match.start() - 80) : match.end() + 80]
    return " ".join(around.split())[:220]


class _TextParser(HTMLParser):
    """Collect ``(line, text)`` pairs for the prose and the math on a page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.prose: list[tuple[int, str]] = []
        self.math: list[tuple[int, str]] = []
        # The element with math or skipped text that the parser is in, and how many elements with
        # the same tag are open in it. Other tags are not counted: HTML lets some stay open.
        self._tag: str | None = None
        self._depth = 0
        self._in_math = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Enter math or skipped text, or go one level deeper in it."""
        if tag == self._tag:
            self._depth += 1
        elif self._tag is None and tag not in _VOID_TAGS:
            attributes = dict(attrs)
            in_math = "math" in (attributes.get("class") or "").split()
            if in_math or tag in _SKIPPED_TAGS or _HIDDEN.search(attributes.get("style") or ""):
                self._tag, self._depth, self._in_math = tag, 1, in_math

    def handle_endtag(self, tag: str) -> None:
        """Go one level up."""
        if tag == self._tag:
            self._depth -= 1
            if not self._depth:
                self._tag = None

    def handle_data(self, data: str) -> None:
        """Keep text that is not blank."""
        if not data.strip():
            return
        if self._tag is None:
            self.prose.append((self.getpos()[0], data))
        elif self._in_math:
            self.math.append((self.getpos()[0], data))


CHECK = Check(
    group="numbers",
    name="rendered-currency",
    report_name="rendered-currency",
    description="Scan rendered HTML for USD/$$/raw-LaTeX currency artifacts",
    find=find,
    note="post-render USD/$$/raw-LaTeX currency artifacts",
    suffix=".html",
    default=False,
)
