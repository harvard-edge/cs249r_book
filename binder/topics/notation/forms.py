r"""Math uses the book's form for subscripts, probability, order, and transposes.

Bad: ``x_{\mathrm{max}}``, ``P(A)``, ``O(n)``, ``4,096``.
Good: ``x_{\text{max}}``, ``\Pr(A)``, ``\mathcal{O}(n)``, ``4{,}096``.

Each volume's transpose convention (``^T`` vs ``^\top``) comes from ``binder.yaml``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.project_config import resolve_volume_names, resolve_volume_transpose
from binder.topics.check import Check, Finding, Page

_MATH = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", re.DOTALL)
_EVERYWHERE = {
    "mathrm-subscript": (
        re.compile(r"_\{?\s*(?:\\mathrm\{|\\rm\s)"),
        "subscript uses \\mathrm/\\rm; write \\text{...}",
    ),
    "capital-P-probability": (
        re.compile(r"(?<![A-Za-z0-9\\_{])P\("),
        "probability written P(...); use \\Pr(...) for events or p(...) for distributions",
    ),
    "bare-big-O": (
        re.compile(r"(?<![A-Za-z\\_{}])(?<!\\mathcal )O\((?=\s*(?:\\log|log|[1nNSdkmBPD])\b)"),
        "asymptotic order written O(...); use \\mathcal{O}(...)",
    ),
    "math-thousands-comma": (
        re.compile(r"(?<![\d{])\d{1,3},\d{3}(?!\d)"),
        "raw comma inside math renders as '4, 096'; write 4{,}096",
    ),
}
_NEEDS_TOP = {
    "transpose-T": (
        re.compile(r"(?:\\(?:mathbf|boldsymbol)\{[^{}]*\}|[\])])\^\{?T\}?(?![A-Za-z{])"),
        "this volume writes a transpose ^\\top; convert ^T",
    ),
}
_NEEDS_T = {
    "transpose-top": (
        re.compile(r"\^\{?\s*\\(?:top|mathsf\{T\})"),
        "transpose written ^\\top or ^{\\mathsf T}; use ^T",
    ),
}


def find(page: Page) -> Iterator[Finding]:
    """Report each form at most once in each piece of math."""
    parts = set(page.path.split("/"))
    vol = next((v for v in resolve_volume_names() if v in parts), None)
    transpose_style = resolve_volume_transpose(vol)
    rules = _EVERYWHERE | (_NEEDS_TOP if "\\top" in transpose_style else _NEEDS_T)
    for line, math in _spans(page.text):
        for name, (pattern, message) in rules.items():
            if pattern.search(math):
                yield Finding(
                    line=line,
                    code=f"notation-{name}",
                    message=message,
                    context=math.strip()[:160],
                )


def _spans(text: str) -> Iterator[tuple[int, str]]:
    """Yield the line and text of math outside code, without inline values."""
    text = re.sub(r"(?ms)^```.*?^```", lambda block: "\n" * block[0].count("\n"), text)
    text = re.sub(r"`\{python\}[^`]*`", "", text).replace("\\$", "  ")
    for match in _MATH.finditer(text):
        yield text.count("\n", 0, match.start()) + 1, match[1] or match[2]


CHECK = Check(
    group="notation",
    name="forms",
    report_name="notation-forms",
    description="Math uses the book's forms (see the Notation page)",
    find=find,
    note="\\text subscripts, \\Pr, \\mathcal{O}, one transpose per volume, and {,} in numbers",
    rule_file="books/config/binder/binder.yaml",
)
