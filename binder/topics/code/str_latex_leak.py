r"""A name that ends in ``_str`` holds plain text, not LaTeX.

Quarto fills in inline values after it has read the math, so LaTeX in one prints as typed.

Bad:

    speedup_str = f"${ratio}\\times$"

Good:

    speedup_math = fmt_math(f"{ratio}\\times")
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import cells

_ASSIGNMENT = re.compile(r"""\s*([A-Za-z_][\w.]*_str)\s*=\s*([fFrR]{0,2}["'].*)$""")
# The commands seen in the book. A new one is safe to add.
_COMMAND = re.compile(
    r"\\\\(?:times|frac|approx|alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|"
    r"mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|"
    r"Phi|Psi|Omega|sqrt|sum|int|cdot|leq|geq|neq|partial|nabla|infty|log|ln|exp|min|max|pm|mp|"
    r"exists|in|notin|to|gets|"  # codespell:ignore notin
    r"forall|mapsto|rightarrow|Rightarrow|prod|equiv|sim|propto|land|lor|neg|text|mathbf|mathit|mathcal|mathbb)\b"
)
# "$5" is a price and f"${rate}" fills in a price; neither opens math.
_MATH = re.compile(r"(?<!\\)\$(?!\{)[^\s$][^$\n]{0,80}?(?<!\\)\$")
_SUPERSCRIPT = re.compile(r"\^\{[^}\n]{1,40}\}")
_LEAKS = (
    ("str_export_dollar_math", _MATH, "`$...$` math"),
    ("str_export_latex_cmd", _COMMAND, r"a LaTeX command (`\\times`, `\\frac`, `\\alpha`, …)"),
    ("str_export_caret_brace", _SUPERSCRIPT, "`^{...}`"),
)


def find(page: Page) -> Iterator[Finding]:
    """Report ``_str`` values that contain LaTeX."""
    for cell in cells(page):
        for number, line in cell.numbered():
            match = _ASSIGNMENT.match(line)
            if not match:
                continue
            name, value = match.groups()
            for code, pattern, what in _LEAKS:
                if pattern.search(value):
                    yield Finding(
                        line=number,
                        code=code,
                        message=(
                            f"`{name}` contains {what}, but `_str` exports must be plain text. "
                            f"Rename to `{name[:-4]}_math` and wrap in `fmt_math(...)`."
                        ),
                        context=line.strip()[:160],
                    )


CHECK = Check(
    group="code",
    name="str-latex-leak",
    report_name="str-latex-leak",
    description="*_str Python exports must not contain raw LaTeX (use fmt_math())",
    find=find,
    note="*_str exports must not contain raw LaTeX",
)
