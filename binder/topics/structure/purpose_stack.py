"""Every chapter opens the same way: a Purpose section, the stack diagram, and a question.

Good::

    ## Purpose {.unnumbered .unlisted}

    ::: {.column-margin}
    ![](images/svg/margin_stack.svg){width="100%"}
    :::

    _Why does a faster accelerator so often leave training no faster?_
"""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.structure.markdown import HOOK_QUESTION, PURPOSE

STACK = "images/svg/margin_stack.svg"
_HEADING = "## Purpose {.unnumbered .unlisted}"
_LONGEST_OPENING = 60  # lines


def find(page: Page) -> Iterator[Finding]:
    """Report what a chapter's opening lacks."""
    if not re.match(r"\d\d_", PurePath(page.path).name):
        return
    start = next((n for n, line in enumerate(page.lines, 1) if PURPOSE.match(line)), None)
    if start is None:
        yield Finding(
            line=1,
            code="purpose_heading_missing",
            message=f"Chapter must begin with a '{_HEADING}' section",
            context=page.lines[0] if page.lines else "",
            suggestion=_HEADING,
        )
        return

    heading = page.lines[start - 1].strip()
    if ".unnumbered" not in heading or ".unlisted" not in heading:
        yield Finding(
            line=start,
            code="purpose_heading_classes",
            message="Purpose heading must include classes: {.unnumbered .unlisted}",
            context=heading,
            suggestion=_HEADING,
        )

    opening = _opening(page, start)
    stack = [number for number, line in opening if "margin_stack.svg" in line]
    if not stack:
        yield Finding(
            line=start,
            code="purpose_stack_missing",
            message=f"Purpose section must include the architecture stack diagram ({STACK})",
            context=heading,
        )
    elif page.file and not (page.file.parent / STACK).is_file():
        yield Finding(
            line=stack[-1],
            code="purpose_stack_file_missing",
            message=f"The architecture stack diagram does not exist: {STACK}",
            context=page.lines[stack[-1] - 1].strip(),
        )
    if not any(HOOK_QUESTION.fullmatch(line) for _, line in opening):
        yield Finding(
            line=start,
            code="purpose_hook_missing",
            message="Purpose section must open with a question in italics (_Why/How ...?_)",
            context=heading,
        )


def _opening(page: Page, start: int) -> list[tuple[int, str]]:
    """Return (line number, line) from the Purpose heading to the next section."""
    lines = []
    for number, line in enumerate(page.lines[start : start + _LONGEST_OPENING], start + 1):
        if line.strip().startswith("## ") and not PURPOSE.match(line.strip()):
            break
        lines.append((number, line.strip()))
    return lines


CHECK = Check(
    group="structure",
    name="purpose-stack",
    report_name="purpose-stack",
    description="Chapters open with Purpose, the stack diagram, and a question",
    find=find,
    note="chapters open with Purpose, the stack diagram, and a question",
)
