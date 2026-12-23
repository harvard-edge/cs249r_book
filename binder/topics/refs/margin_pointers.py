"""A margin pointer sends the reader to one section of another chapter.

Good::

    ::: {.column-margin .margin-pointer}
    ↩ The cost of waiting for a batch to fill is established in @sec-serving-batching.
    :::

- ``↩`` points to an earlier chapter and says "established in".
- ``↪`` points to a later chapter and says "developed", "measured", "operationalized", or
  "enforced in". It may also point to an appendix, "collected for reference in". The labels
  **Byte layout:** and **Protocol:** go only on these, and only for an appendix.
- ``⇄`` opens with **Contrast:**.

A chapter points to a section once, and never to its own sections.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Iterator, Optional, Sequence, Union

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_POINTER = re.compile(
    r"^::: \{\.column-margin \.margin-pointer\}\n\s*([^\n]+?)\s*\n:::\s*$", re.MULTILINE
)
_FENCE = re.compile(r"^:{3,}\s*(\S.*)?$")
_REFERENCE = re.compile(r"@[Ss](ec-[A-Za-z0-9_-]*[A-Za-z0-9])")
_LABEL = re.compile(r"\{#(sec-[A-Za-z0-9_-]+)")
_VOLUME = re.compile(r"(?:^|/)(vol[1-4])/")
_CHAPTER = re.compile(r"(\d\d)_")

# "is established in @sec-x" and "the bound established in @sec-x" are both fine.
_BACK = re.compile(r"\bestablished\b[^.@]*\bin @")
_FORWARD = re.compile(r"\b(?:developed|measured|operationalized|enforced)\b[^.@]*\bin @")
_REFERENCE_MATERIAL = re.compile(r"\bcollected for reference in @")
_FORMAT_LABEL = re.compile(r"\*\*(?:Byte layout|Protocol):\*\*")

# Where a section is: a chapter number, "appendix", or "front".
_Home = Union[int, str]


def find_in_volume(pages: Sequence[Page], volume: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each pointer that breaks the form."""
    homes = {label: _home(page) for page in volume for label in _LABEL.findall(page.text)}
    for page in pages:
        chapter, folder = _home(page), _VOLUME.search(page.path)
        if not folder or not isinstance(chapter, int):
            continue
        nested = _nested_pointers(page)
        seen: dict[str, int] = {}
        for match in _POINTER.finditer(page.text):
            line, text = page.text.count("\n", 0, match.start()) + 2, match[1]
            labels = [f"s{label}" for label in _REFERENCE.findall(text)]
            if line - 1 in nested:
                problem = (
                    "pointer sits inside a callout or other fenced div; place it after the block"
                )
            elif text[0] not in "↩↪⇄":
                problem = "pointer line must start with ↩, ↪, or ⇄"
            elif len(labels) != 1:
                problem = f"pointer cites {len(labels)} @sec- labels; exactly one is required"
            else:
                [label] = labels
                problem = f"@{label} is not defined in {folder[1]}"
                if label in homes:
                    problem = _problem(text, homes[label], chapter)
                if not problem and label in seen:
                    problem = (
                        f"second pointer to @{label} in this chapter (first at line {seen[label]})"
                    )
                seen.setdefault(label, line)
            if problem:
                yield page, Finding(line, "margin-pointer", problem, text[:120])


def _home(page: Page) -> _Home:
    """Return where the sections of a page are."""
    path = PurePosixPath(page.path)
    if chapter := _CHAPTER.match(path.parent.name):
        return int(chapter[1])
    return "appendix" if "appendix" in path.name or path.parent.name == "appendices" else "front"


def _nested_pointers(page: Page) -> set[int]:
    """Return the lines of the pointers that open inside another div."""
    nested, depth = set(), 0
    for number, line in lines_outside_code(page.lines):
        if fence := _FENCE.match(line):
            if fence[1]:
                if depth and "margin-pointer" in fence[1]:
                    nested.add(number)
                depth += 1
            elif depth:
                depth -= 1
    return nested


def _problem(text: str, target: _Home, chapter: int) -> Optional[str]:
    """Return what is wrong with the arrow or the wording of a pointer, or None."""
    arrow = text[0]
    earlier = isinstance(target, int) and target < chapter
    later = target == "appendix" or (isinstance(target, int) and target > chapter)
    format_label = _FORMAT_LABEL.search(text)
    if target == chapter:
        return "pointer targets its own chapter; same-chapter references stay in prose"
    if arrow == "↩" and not earlier:
        return "↩ must point to an earlier chapter"
    if arrow == "↪" and not later:
        return "↪ must point to a later chapter or an appendix"
    if arrow == "↩" and not _BACK.search(text):
        return '↩ pointer wording uses "established in"'
    if arrow == "↪" and not format_label and not _FORWARD.search(text):
        if target != "appendix" or not _REFERENCE_MATERIAL.search(text):
            return (
                '↪ pointer wording uses "developed / measured / operationalized / enforced in" '
                '(an appendix target may use "collected for reference in")'
            )
    if arrow == "⇄" and not text.startswith("⇄ **Contrast:**"):
        return "⇄ pointer must open with **Contrast:**"
    if format_label and not (arrow == "↪" and format_label.start() == 2):
        return (
            "**Byte layout:** / **Protocol:** labels go only on ↪ pointers, right after the arrow"
        )
    if format_label and target != "appendix":
        return "**Byte layout:** / **Protocol:** pointers must target an appendix section"
    return None


CHECK = Check(
    group="refs",
    name="margin-pointers",
    report_name="margin-pointers",
    description="Margin navigation pointers follow the house form",
    find_in_volume=find_in_volume,
    note="margin pointers cite one section of the same volume; the arrow and wording fit it",
)
