"""No comment sits between the first line of a figure and its image.

Bad::

    ::: {#fig-scaling}
    <!-- redraw this -->
    ![](images/svg/scaling.svg)
    :::

Quarto then puts the image inside the caption, and the PDF fails with "Missing number,
treated as zero". Put the comment above the figure.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_FIGURE = re.compile(r"^:::+\s*\{#fig-")


def find(page: Page) -> Iterator[Finding]:
    """Report each figure whose image follows a comment."""
    lines = page.lines
    for number, line in lines_outside_code(lines):
        if not _FIGURE.match(line) or not "".join(lines[number : number + 1]).lstrip().startswith(
            "<!--"
        ):
            continue
        end = number
        while end < len(lines) and "-->" not in lines[end]:
            end += 1
        if "".join(lines[end + 1 : end + 2]).lstrip().startswith("!["):
            yield Finding(
                line=number + 1,
                code="fig_div_comment_before_image",
                message=(
                    "An HTML comment sits between the figure div opener and its image, so the "
                    "PDF puts the image inside the caption and fails. Move the comment above "
                    "the ::: {#fig-...} line."
                ),
                context=lines[number].strip()[:120],
            )


CHECK = Check(
    group="labels",
    name="fig-div-comment",
    report_name="fig-div-comment",
    description="HTML comment before a figure image",
    find=find,
    note="no HTML comment between a {#fig-} div opener and its image",
)
