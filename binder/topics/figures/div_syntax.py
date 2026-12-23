"""A numbered figure is a div, not a labeled image or a set of code-cell options.

Bad:  ``![Caption](images/svg/scaling.svg){#fig-scaling}``
Good::

    ::: {#fig-scaling fig-cap="**Scaling**: ..." fig-alt="..."}
    ![](images/svg/scaling.svg)
    :::
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_LABELED_IMAGE = re.compile(r"!\[.*\]\s*\([^)]+\)\s*\{#fig-")
_CELL_OPTION = re.compile(r"^#\|\s*(fig-cap|fig-alt)\s*[:=]")


def find(page: Page) -> Iterator[Finding]:
    """Report each labeled image and each caption written as a code-cell option."""
    for number, line in enumerate(page.lines, 1):
        text = line.strip()
        if _LABELED_IMAGE.search(line):
            yield Finding(
                line=number,
                code="markdown_image_fig",
                message="Use div syntax for figures, not ![Caption](path){#fig-...}",
                context=text[:80],
            )
        if _CELL_OPTION.match(text):
            yield Finding(
                line=number,
                code="chunk_fig_option",
                message="Use div syntax for fig-cap/fig-alt, not #| chunk options",
                context=text[:80],
            )


CHECK = Check(
    group="figures",
    name="div-syntax",
    report_name="div-syntax",
    description="Enforce figure div syntax (no markdown-image or chunk fig-cap/fig-alt)",
    find=find,
    note="figures are ::: {#fig-X} divs",
)
