r"""Every dollar sign and brace in math has its partner.

Bad: ``\left\{ x \right}``, ``$\{1, 2}$``, ``< 1$``, ``$`{python} x_str`$``.
Good: ``\left\{ x \right\}``, ``$\{1, 2\}$``, ``$<1$``, ```{python} x_math```.

Each of these stops the PDF build, far from the edit that caused it. In August 2026 a
cleanup script broke 38 formulas this way and every other check passed.
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import INLINE_CODE

# HTML shows this one correctly, but LaTeX does not accept a "$" before a digit as a close.
_SPLIT_MATH = re.compile(r"(?<!\\)\$`\{python\}")
_BARE_DELIMITER = re.compile(r"\\(left|right)\s*([{}])")
# "\$" is a literal dollar sign. "\\$" is a line break and then math.
_DOLLAR = re.compile(r"(?<!\\)(?:\\\\)*\$")
_MATH = re.compile(r"(?<!\\)\$(.+?)(?<!\\)\$")
_CAPTION = re.compile(r"\b(?:fig|tbl|lst)-(?:cap|alt)\s*=")


def find(page: Page) -> Iterator[Finding]:
    """Report math that cannot compile."""
    display: list[str] = []  # the lines so far of an open $$ block
    opened = 0
    for number, raw, in_tikz in _lines_with_math(page.lines):
        context = raw.strip()[:120]
        if not in_tikz and _SPLIT_MATH.search(raw):
            yield Finding(
                line=number,
                code="latex_split_math_inline",
                message=(
                    "A math `$` touches an inline `{python}` value, so one equation is split "
                    "around the substitution. It renders in HTML but breaks the PDF. Export the "
                    "whole expression from the cell with fmt_math as a `_math` string."
                ),
                context=context,
            )
        line = INLINE_CODE.sub(lambda match: " " * len(match[0]), raw)
        for match in _BARE_DELIMITER.finditer(line):
            yield Finding(
                line=number,
                code="latex_bare_delimiter",
                message=(
                    f"`\\{match[1]}{match[2]}` uses a bare brace. \\left and \\right need an "
                    f"ESCAPED brace: write `\\{match[1]}\\{match[2]}`. A bare brace here does "
                    "not compile."
                ),
                context=context,
            )
        marks = line.count("$$")
        if display:
            display.append(line)
            if marks:
                yield from _unbalanced_braces(" ".join(display), opened, context)
                display = []
        elif marks == 1:
            display, opened = [line], number
        elif marks:
            yield from _unbalanced_braces(line, number, context)
        else:
            yield from _inline_faults(line, number, context, in_tikz)
    if display:
        yield from _unbalanced_braces(" ".join(display), opened, page.lines[-1].strip()[:120])


def _lines_with_math(lines: Sequence[str]) -> Iterator[tuple[int, str, bool]]:
    """Yield ``(number, line, in_tikz)`` outside code. TikZ labels contain math too."""
    in_code = in_tikz = False
    for number, line in enumerate(lines, 1):
        text = line.strip()
        if text.startswith("```"):
            in_code = not in_code
            in_tikz = in_code and "tikz" in text.lower()
        elif in_tikz or not in_code:
            yield number, line, in_tikz


def _inline_faults(line: str, number: int, context: str, in_tikz: bool) -> Iterator[Finding]:
    """Report an odd dollar sign, or unbalanced braces in the math on one line."""
    if _CAPTION.search(line):
        line = line.replace("\\\\", "\\")  # an attribute doubles each backslash
    if len(_DOLLAR.findall(line)) % 2:
        yield Finding(
            line=number,
            code="latex_unbalanced_dollar",
            message=(
                "Odd number of unescaped `$` on this line, so an inline math span is not "
                "closed. Usual cause: an opening `$` was dropped (`$<1$` becoming `< 1$`). "
                "Escape a currency dollar as `\\$`."
            ),
            context=context,
        )
    elif not in_tikz:  # braces in TikZ group options and labels
        for match in _MATH.finditer(line):
            yield from _unbalanced_braces(match[1], number, context)


def _unbalanced_braces(math: str, number: int, context: str) -> Iterator[Finding]:
    r"""Report a formula whose ``\{`` and ``\}`` do not match in number."""
    opens = len(re.findall(r"(?<!\\)\\\{", math))
    closes = len(re.findall(r"(?<!\\)\\\}", math))
    if opens == closes:
        return
    if opens > closes:
        message = (
            f"{opens} `\\{{` but {closes} `\\}}` in this math span: a set brace is not closed. "
            "Usual cause: a cleanup pass stripped the backslash, turning `\\}` into a plain "
            "`}` that LaTeX reads as a group close."
        )
    else:
        message = (
            f"{closes} `\\}}` but {opens} `\\{{` in this math span: "
            "a closing set brace has no opener."
        )
    yield Finding(number, "latex_unbalanced_escaped_brace", message, context)


CHECK = Check(
    group="math",
    name="latex-balance",
    report_name="latex-balance",
    description="LaTeX math balance",
    find=find,
    note="unbalanced $, bare \\left}/\\right}, unclosed \\{, $ split around {python}",
)
