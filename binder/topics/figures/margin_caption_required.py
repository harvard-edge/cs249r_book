"""A margin figure has a one-line italic caption below it.

Good::

    ::: {.column-margin}
    ![](images/svg/queue.svg)

    *Waiting time climbs as the server fills.*
    :::

Margin figures have no number, so the other caption checks do not see them. The
architecture stack that opens each chapter (``margin_stack.svg``) needs no caption.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.captions import UNCAPTIONED_PAGES
from binder.topics.check import Check, Finding, Page

_MARGIN = re.compile(r"^(:{3,})\s*\{[^}]*\.column-margin[^}]*\}\s*$")
_IMAGE = re.compile(r"!\[[^\]]*\]\s*\(|\\includegraphics")
_ITALIC_LINE = re.compile(r"^\*(?!\*)(.+?)(?<!\*)\*$")
_BOLD_LINE = re.compile(r"^\*\*[^*].*\*\*:?$")


def find(page: Page) -> Iterator[Finding]:
    """Report each margin figure whose caption is missing or above the image."""
    index = 0
    while index < len(page.lines):
        opening = _MARGIN.match(page.lines[index])
        if not opening:
            index += 1
            continue
        end = index + 1
        while end < len(page.lines) and page.lines[end].strip() != opening[1]:
            end += 1
        yield from _caption_problem(page, index, end)
        index = end + 1


def _caption_problem(page: Page, start: int, end: int) -> Iterator[Finding]:
    """Report the div that opens on line index ``start`` if its caption is wrong."""
    body = [line.strip() for line in page.lines[start + 1 : end]]
    images = [i for i, line in enumerate(body) if _IMAGE.search(line)]
    if not images or any("margin_stack.svg" in line for line in body):
        return
    captions = [i for i, line in enumerate(body) if _ITALIC_LINE.match(line)]
    if not captions:
        bold = any(_BOLD_LINE.match(line) for line in body)
        detail = "a bold line is used instead" if bold else "no italic line found"
        yield Finding(
            line=start + 1,
            code="margin_figure_missing_caption",
            message=(
                f"Margin figure has no italic caption ({detail}). Add a one-line `*…*` "
                "caption below the image saying why the figure is shown."
            ),
            context=page.lines[start].strip()[:120],
        )
    elif captions[0] < images[0]:
        yield Finding(
            line=start + captions[0] + 2,
            code="margin_figure_caption_above_image",
            message="Margin-figure caption sits above the image. Move it below the image.",
            context=body[captions[0]][:120],
        )


CHECK = Check(
    group="figures",
    name="margin-caption-required",
    report_name="margin-caption-required",
    description="`.column-margin` figures must carry a one-line italic *caption* below the image",
    find=find,
    note=".column-margin figures need a one-line italic *caption*",
    skip=UNCAPTIONED_PAGES,
    baseline="margin_caption_required",
)
