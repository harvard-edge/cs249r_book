r"""Spaces surround the times sign in a product.

Bad: ```{python} a_str`$\times$3``. Good: ```{python} a_str` $\times$ 3``.
A multiplier such as ``5$\times$ faster`` is not a product.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import excerpt

_TIGHT = (
    re.compile(r"`\$\\times\$[`\d$]"),  # inline code, then code, a number, or math
    re.compile(r"\d\$\\times\$`"),  # a number, then inline code
)


def find(page: Page) -> Iterator[Finding]:
    """Report products without spaces."""
    for number, line in lines_outside_code(page.lines):
        for pattern in _TIGHT:
            for match in pattern.finditer(line):
                yield Finding(
                    line=number,
                    code="times_product_spacing",
                    message="Add space around $\\times$ in product (e.g. ` $\\times$ ` not `$\\times$`)",
                    context=excerpt(line, *match.span()),
                    severity="warning",
                )


CHECK = Check(
    group="math",
    name="times-product-spacing",
    report_name="times-product-spacing",
    description="Space around $\\times$ in product expressions",
    find=find,
    note="space before $\\times$ after inline code",
)
