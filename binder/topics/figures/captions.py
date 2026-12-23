"""Every numbered figure has a caption and alt text.

Bad:  ``::: {#fig-scaling}``
Good: ``::: {#fig-scaling fig-cap="**Scaling**: ..." fig-alt="Line chart of ..."}``

A figure drawn by a code cell with a ``fig-`` label needs both as well. The text in
``![...](image.svg)`` counts as a caption.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.figures.markdown import code_cells

_LABEL = re.compile(r"\{#(fig-[a-zA-Z0-9_-]+)[\s}]")
_CAPTION = re.compile(r'fig-cap="[^"]+')
_ALT_TEXT = re.compile(r'fig-alt="[^"]+')
_IMAGE_TEXT = re.compile(r"!\[(.+?)\]\(")


def find(page: Page) -> Iterator[Finding]:
    """Report each figure that lacks a caption, alt text, or both."""
    seen = set()
    for number, line in enumerate(page.lines, 1):
        match = _LABEL.search(line)
        if not match:
            continue
        seen.add(match[1])
        image_text = _IMAGE_TEXT.search(line)
        caption = _CAPTION.search(line) or (image_text and image_text[1].strip())
        yield from _incomplete(match[1], number, caption, _ALT_TEXT.search(line), line.strip())
    for cell in code_cells(page, r"^```\{(?:python|r|julia|ojs)"):
        label = cell.options.get("label", "")
        if label.startswith("fig-") and label not in seen:
            seen.add(label)
            caption, alt_text = cell.options.get("fig-cap"), cell.options.get("fig-alt")
            yield from _incomplete(
                label, cell.start, caption, alt_text, f"code-cell figure {label}"
            )


def _incomplete(
    label: str, line: int, caption: Optional[object], alt_text: Optional[object], context: str
) -> Iterator[Finding]:
    """Report what the figure is missing, if anything."""
    parts = [("caption", caption), ("alt-text", alt_text)]
    missing = [name for name, present in parts if not present]
    if missing:
        yield Finding(
            line=line,
            code="incomplete_figure",
            message=f"Figure {label} missing: {', '.join(missing)}",
            context=context[:120],
        )


CHECK = Check(
    group="figures",
    name="captions",
    report_name="figures",
    description="Check figures have captions and alt-text",
    find=find,
    note="every numbered figure has a caption and alt text",
)
