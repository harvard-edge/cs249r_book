"""An appendix opens with one paragraph that says what it is for.

Bad: ``## Purpose``, or a question in italics. Those open chapters; a reader comes to an
appendix to look something up.
"""

from __future__ import annotations

import itertools
import re
from pathlib import PurePath
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page

_QUESTION = re.compile(r"_.*\?_")


def find(page: Page) -> Iterator[Finding]:
    """Report an appendix that opens like a chapter, or not with exactly one paragraph."""
    if not PurePath(page.path).name.startswith("appendix_"):
        return
    title, paragraphs, heading = _opening(page)
    if heading and page.lines[heading - 1].startswith("## ") and "Purpose" in _at(page, heading):
        yield _finding(
            heading,
            "Appendix has a Purpose heading, which only chapters have; "
            "open with one paragraph and no heading",
            _at(page, heading),
        )
    questions = [text for text in paragraphs if _QUESTION.fullmatch(text)]
    for text in questions:
        yield _finding(
            heading or title, "Appendix opens with a question in italics; only chapters do", text
        )
    if len(paragraphs) != 1 and not questions:
        yield _finding(
            title,
            f"Appendix has {len(paragraphs)} opening paragraphs; it needs exactly one",
            paragraphs[0] if paragraphs else "(none)",
        )


def _opening(page: Page) -> tuple[int, list[str], Optional[int]]:
    """Return the title's line, the paragraphs under it, and the line where they end.

    They end at the first heading or ``:::`` box, or at the end of the page (None).
    """
    title = next((n for n, line in enumerate(page.lines, 1) if line.startswith("# ")), 0)
    body = [line.strip() for line in page.lines[title:]]
    end = next((i for i, line in enumerate(body) if line.startswith(("##", ":::"))), None)
    paragraphs = [
        " ".join(lines) for has_text, lines in itertools.groupby(body[:end], key=bool) if has_text
    ]
    return title, paragraphs, None if end is None else title + end + 1


def _at(page: Page, number: int) -> str:
    return page.lines[number - 1].strip()


def _finding(line: int, message: str, context: str) -> Finding:
    return Finding(line, "appendix_opening_shape", message, context[:120])


CHECK = Check(
    group="structure",
    name="appendix-opening",
    report_name="appendix-opening-shape",
    description="Appendices open with one paragraph and no heading",
    find=find,
    note="appendices open with one paragraph, without a Purpose heading or a question",
)
