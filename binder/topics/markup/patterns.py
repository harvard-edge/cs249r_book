r"""Markdown that Pandoc accepts but prints wrongly.

Bad::

    It costs $1,000 to run {python} hours` on 5x faster chips.

Good::

    It costs \$1,000 to run `{python} hours` on 5$\times$ faster chips.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.cli.core.validation_types import _inline_python_math_spans
from binder.topics.check import Check, Finding, Page

# (code, pattern, message, severity), each tested on one line.
_RULES = (
    ("missing_opening_backtick", re.compile(r"(?<!`)(\{python\}\s+\w+`)"),
     "Missing opening backtick on inline Python", "error"),
    ("dollar_before_python", re.compile(r"\$\{python\}\s+\w+`"),
     "Dollar sign instead of backtick before {python}", "error"),
    ("quad_asterisks", re.compile(r"\*{4,}"),
     "Quad asterisks — likely malformed bold/italic", "warning"),
    ("footnote_in_table", re.compile(r"^\|.*\[\^fn-[^\]]+\].*\|"),
     "Footnote in table cell — may break PDF", "warning"),
    ("double_dollar_python", re.compile(r"\$\$[^$]*`\{python\}"),
     "Inline Python in display math", "error"),
)

# A price whose ``$`` would open math. Each branch leaves out amounts that are math.
_CURRENCY = re.compile(
    # $1,000 but not $25,000 \times
    r"(?<!\\)\$[0-9]{1,3}(?:,[0-9]{3})+(?=\s(?!\s*\\times)|,[0-9]|\)|$)"
    # $4.00 but not $1.5 \times, $4.6 /, or $0.5$
    r"|(?<!\\)\$[0-9]+\.[0-9]+"
    r"(?=\s(?!\s*\\times)(?!\s*/)(?!\s*-)(?!\s*\+)(?!\s*\\ll)|,[0-9]|\)|$|/)(?!\\$)"
    # $50 million
    r"|(?<!\\)\$[0-9]+(?=\s+(?:million|billion|thousand|M|B|K|per|each|/))"
)
_MATH = re.compile(r"(?<!\\)\$(?!\$)(?!`)(.+?)(?<!\\)\$")

_GRID_BORDER = re.compile(r"^\+[-:=+]+\+$")
_PYTHON_EXPONENT = re.compile(r"\^\{[^}]*`\{python\}[^`]*`[^}]*\}")

# "5x faster" or "`{python} n`x faster", but not "8x A100" or "MI300x chips".
_LETTER_X = re.compile(r"`x\s+[a-z]|(?<![A-Z])\dx\s+[a-z]")
_HEX = re.compile(r"0x[0-9a-fA-F]")
_XREF_ENDING_IN_X = re.compile(r"@(?:tbl|fig|sec|eq|lst|algo)-[a-z0-9_-]+x\b", re.IGNORECASE)
_ATTRIBUTES = re.compile(r"\{[^{}]*(?:#[A-Za-z0-9_-]+|\.[A-Za-z0-9_-]+)[^{}]*\}")
_ALT_TEXT = re.compile(r'fig-alt\s*=\s*"')


def find(page: Page) -> Iterator[Finding]:
    """Report each broken pattern outside code blocks."""
    in_grid = False
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        if _GRID_BORDER.match(text):
            in_grid = True
        elif text and not text.startswith("|"):
            in_grid = False
        if in_grid and "`{python}" in line:
            yield Finding(
                number,
                "grid_table_python",
                "Grid table with inline Python — convert to pipe table",
                context=text[:120],
            )
        for span in _python_in_math(line):
            yield Finding(
                number,
                "python_in_dollar_math",
                "Inline Python inside $...$ math block",
                context=span[:120],
            )
        for match in _letter_x(line):
            yield Finding(
                number,
                "lowercase_x_multiplication",
                "Lowercase 'x' used as multiplication — use $\\times$ instead",
                context=match,
                severity="warning",
            )
        for code, pattern, message, severity in _RULES:
            for match in pattern.finditer(line):
                yield Finding(number, code, message, context=match[0][:120], severity=severity)
        for match in _CURRENCY.finditer(_MATH.sub("MATHSPAN", line)):
            yield Finding(
                number,
                "unescaped_currency",
                "Unescaped dollar before number — use \\$ for currency",
                context=match[0][:120],
                severity="warning",
            )


def _python_in_math(line: str) -> Iterator[str]:
    """Yield math spans with inline Python anywhere but in an exponent."""
    for span in _inline_python_math_spans(line):
        inner = span[2:-2] if span.startswith(r"\(") else span[1:-1]
        if "{python}" in _PYTHON_EXPONENT.sub("", inner):
            yield span


def _letter_x(line: str) -> Iterator[str]:
    """Yield each letter x that stands for a multiplication sign."""
    if _ALT_TEXT.search(line) or line.lstrip().startswith("\\index"):
        return
    prose = _XREF_ENDING_IN_X.sub("", _ATTRIBUTES.sub("", line))
    for match in _LETTER_X.finditer(prose):
        if not _HEX.match(prose[max(0, match.start() - 1) : match.end()]):
            yield match[0]


CHECK = Check(
    group="markup",
    name="patterns",
    report_name="rendering",
    description="Check for problematic rendering patterns",
    find=find,
    note="low-level markup (backticks, dollar signs, asterisks)",
)
