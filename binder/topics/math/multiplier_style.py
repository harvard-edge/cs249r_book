r"""Multipliers come from ``fmt_multiple``, and other times signs are ``$\times$``.

Bad: ``fmt(5, suffix="x")``, ``3× faster``, ``2$\times$3``.
Good: ``fmt_multiple(5)``, ``3$\times$ faster``, ``2 $\times$ 3``.

Alt text and titles show LaTeX as typed, so ``×`` is right there.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import cell_lines, excerpt

_SUFFIX = re.compile(r"""suffix\s*=\s*(["'])(.*?)\1""")
_FMT_SCI_IN_MATH = re.compile(
    r"^\s*[A-Za-z_]\w*(?:_math|_eq)\s*=|fmt_math\(|\bMarkdownStr\s*\(\s*f?[\"']\$"
)
_PLAIN_TEXT = re.compile(r"""\b(?:alt|title)\s*=\s*(["'])(?:\\.|(?!\1).)*""")
_MULTIPLIER_THEN_TIMES = re.compile(
    r"`\{python\}\s+(?:[A-Za-z_]\w*\.)*(?:\w*_)?mult(?:_\w*)?_str`\s*(?:\$?\\times|×|x\b)"
)
# A product touches its right side. A multiplier has a space there, as in "5$\times$ faster".
_TIGHT_PRODUCT = re.compile(r"(?<=\S)(\s*)(\$\\times\$)(?=[`$\\(\d])")


def find(page: Page) -> Iterator[Finding]:
    """Report multiplier faults in cells and in prose."""
    for number, line in cell_lines(page):
        for code, message, suggestion in _cell_faults(line):
            yield Finding(number, code, message, line.strip()[:160], suggestion)
    for number, line in lines_outside_code(page.lines):
        yield from _prose_faults(number, line)


def _cell_faults(line: str) -> Iterator[tuple[str, str, str]]:
    """Yield the code, message, and suggestion of each fault on a line of a cell."""
    for match in _SUFFIX.finditer(line):
        if match[2].strip().lower() == "x" or "×" in match[2]:
            yield (
                "body_multiplier_suffix",
                f"Body-prose multiplier uses suffix={match[2]!r}; "
                "use fmt_multiple so the typed formatter owns the glyph.",
                "Replace fmt(..., suffix=...) with fmt_multiple(...), rename the export to "
                "*_mult_str, and use the computed ref by itself in prose.",
            )
    if re.search(r"\bfmt_sci\s*\(", line) and _FMT_SCI_IN_MATH.search(line):
        yield (
            "fmt_sci_math_context",
            "fmt_sci() emits Unicode scientific notation for plain-text contexts, not prose math.",
            "For prose math, use sci_latex(...) wrapped with fmt_math(...). "
            "Keep fmt_sci() for plain-text examples, labels, or logs.",
        )


def _prose_faults(number: int, line: str) -> Iterator[Finding]:
    """Report the faults on a line of prose or a table."""
    if "×" in _PLAIN_TEXT.sub("", line):
        yield Finding(
            line=number,
            code="unicode_times_in_prose",
            message="Raw Unicode × appears in rendered prose or table text.",
            context=line.strip()[:160],
            suggestion=(
                "Use `$\\times$` in rendered prose/tables. Raw × is reserved for plain-text "
                "contexts such as alt text, plot labels, code fences, and ASCII diagrams."
            ),
        )
    for _ in _MULTIPLIER_THEN_TIMES.finditer(line):
        yield Finding(
            line=number,
            code="mult_double_glyph",
            message="Computed multiplier ref is followed by another times glyph.",
            context=line.strip()[:160],
            suggestion=(
                "Remove the prose times glyph. fmt_multiple/fmt_multiple_range already emits ×; "
                "use the `{python} *_mult_str` ref alone."
            ),
        )
    for match in _TIGHT_PRODUCT.finditer(line):
        yield Finding(
            line=number,
            code="times_product_spacing",
            message="Arithmetic product has tight `$\\times$` without spaces.",
            context=excerpt(line, *match.span(2), before=30, after=30),
            suggestion=(
                "Put spaces around product operators: `a $\\times$ b`. "
                "Compact multiplier prose remains `N$\\times$ faster`."
            ),
        )


CHECK = Check(
    group="math",
    name="multiplier-style",
    report_name="math-multiplier-style",
    description="Multiplier suffixes, Unicode times, and product spacing",
    find=find,
    note="body-prose multiplier suffixes, Unicode ×, product spacing",
    default=False,
)
