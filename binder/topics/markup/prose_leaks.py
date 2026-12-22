r"""LaTeX habits that Markdown prints as they are.

Bad: ``0.85~million`` prints the tilde, and ``128$\times$32`` prints raw math,
because Pandoc does not close math at a ``$`` followed by a digit.

Good: ``0.85 million`` and ``$128 \times 32$``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_CODE_BLOCK = re.compile(r"(?ms)^```.*?^```")
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_INLINE_PYTHON = re.compile(r"`\{python\}[^`]*`")
_MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$", re.S)
_SUBSCRIPT = re.compile(r"~[^~\s]{1,12}~")  # CO~2~

_GLUED_TIMES = re.compile(r"[0-9A-Za-z]\$\\times\$[0-9A-Za-z]")
_TIE = re.compile(r"[A-Za-z0-9.]~[A-Za-z0-9]")
_CAPTION = re.compile(r'fig-(?:cap|alt)="([^"]*)"')
_LOST_ESCAPE = re.compile(r"(?<!\\)\\[,;:! _]")
_VALUE = "\x01"  # stands for an inline {python} value


def find(page: Page) -> Iterator[Finding]:
    """Report each leak outside code."""
    text = page.text
    outside_blocks = _blank(_CODE_BLOCK, text)
    prose = _blank(_INLINE_CODE, outside_blocks)
    for number, line in enumerate(outside_blocks.split("\n"), 1):
        for _ in range(_closers_before_a_value(line)):
            yield Finding(
                number,
                "math-closer-before-inline-ref",
                "a $ closer right before an inline {python} value renders as $ + digit; "
                "move the value outside the math or use a Unicode symbol",
                context=line[:120],
            )
    for match in _CAPTION.finditer(text):
        if _LOST_ESCAPE.search(match[1]):
            yield Finding(
                _line_of(text, match.start()),
                "caption-attr-escape",
                "inside a fig-cap/fig-alt attribute, \\, and similar escapes lose their "
                "backslash; double it (\\\\,)",
                context=match[1][:120],
            )
    for match in _GLUED_TIMES.finditer(prose):
        yield _at(
            page,
            match.start(),
            "math-closer-digit",
            "a $ closer followed by a digit is not math to Pandoc; write $128 \\times 32$",
        )
    for match in _TIE.finditer(_blank(_SUBSCRIPT, _blank(_MATH, prose))):
        yield _at(
            page,
            match.start() + 1,
            "latex-tie",
            "LaTeX tie ~ prints a literal tilde in Markdown; use a plain space",
        )


def _blank(pattern: re.Pattern[str], text: str) -> str:
    """Replace each match with spaces, so that positions and line numbers stay the same."""
    return pattern.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), text)


def _closers_before_a_value(line: str) -> int:
    """Count the ``$`` signs that close math directly before an inline value."""
    line = _blank(_INLINE_CODE, _INLINE_PYTHON.sub(_VALUE, line))
    line = line.replace("\\$", "  ").replace("$$", "  ")
    pieces = line.split("$")
    return sum(piece.startswith(_VALUE) for piece in pieces[2::2])


def _line_of(text: str, position: int) -> int:
    """Return the 1-based line number of a position in the text."""
    return text.count("\n", 0, position) + 1


def _at(page: Page, position: int, code: str, message: str) -> Finding:
    """Build a finding that shows the source line at a position."""
    number = _line_of(page.text, position)
    return Finding(number, code, message, context=page.text.split("\n")[number - 1][:120])


CHECK = Check(
    group="markup",
    name="prose-leaks",
    report_name="prose-tex-leaks",
    description="No literal TeX ties or glued math closers in prose",
    find=find,
    note="LaTeX ties (0.85~million) and a math closer glued to a digit "
    "(128$\\times$32) in Markdown prose",
)
