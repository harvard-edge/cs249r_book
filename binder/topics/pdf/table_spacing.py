"""Text after a table does not touch the table's bottom line.

Bad: the next paragraph starts 1 point below the line. Good: at least 6 points.

The check finds tables by their lines, since a PDF does not say what is a table: three or
more of the same width, one above the other. A plot's grid looks the same, so the text below
must also read like a sentence or a label such as "Insight:".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.pdf.built import counted, missing_package

_CLOSEST = 6.0  # points
_SMALLEST_TEXT = 8.5  # points; labels in figures are smaller
_LABELS = (
    "Challenge:",
    "Consequence:",
    "Context:",
    "Failure mode:",
    "Given:",
    "Insight:",
    "Lesson:",
    "Problem:",
    "Resolution:",
    "Systems insight:",
    "Systemsinsight:",
    "Systems lesson:",
    "Systemslesson:",
    "Takeaway:",
    "Why it matters:",
)
CODE = "table-prose-crowding"


@dataclass(frozen=True)
class Strip:
    """A line of text, or a ruled line whose ``text`` is "", on a page."""

    x0: float
    x1: float
    top: float
    text: str = ""
    size: float = 0.0

    def overlap(self, other: Strip) -> float:
        """Return how wide the part is that is above or below another strip."""
        return max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0))


def _in_body(sheet: Any, x0: float, top: float) -> bool:
    """Return True for what is not in the header, the footer, or the outer margin."""
    return sheet.height * 0.06 < top < sheet.height * 0.94 and x0 <= sheet.width * 0.88


def _rules(sheet: Any) -> list[Strip]:
    """Return the ruled lines that are long enough for a table."""
    return [
        Strip(line["x0"], line["x1"], line["top"])
        for line in sheet.lines
        if line["x1"] - line["x0"] >= 120
        and abs(line["height"]) <= 1.0
        and _in_body(sheet, line["x0"], line["top"])
    ]


def _table_bottoms(rules: Sequence[Strip]) -> Iterator[Strip]:
    """Yield the last line of each group of three or more with the same width."""
    groups: list[list[Strip]] = []
    for rule in sorted(rules, key=lambda rule: (rule.x0, rule.x1, rule.top)):
        for group in groups:
            if abs(group[0].x0 - rule.x0) <= 6.0 and abs(group[0].x1 - rule.x1) <= 6.0:
                group.append(rule)
                break
        else:
            groups.append([rule])
    for group in groups:
        if len(group) >= 3:
            yield max(group, key=lambda rule: rule.top)


def _text_lines(sheet: Any) -> list[Strip]:
    """Join the characters of a page into lines of text."""
    rows: list[list[dict]] = []
    for char in sorted(sheet.chars, key=lambda char: (char["top"], char["x0"])):
        if _in_body(sheet, char["x0"], char["top"]):
            row = next((row for row in rows if abs(row[0]["top"] - char["top"]) < 2.0), None)
            if row is None:
                rows.append([char])
            else:
                row.append(char)
    lines = []
    for row in rows:
        row.sort(key=lambda char: char["x0"])
        text = _joined(row)
        if text:
            lines.append(
                Strip(
                    row[0]["x0"],
                    max(char["x1"] for char in row),
                    min(char["top"] for char in row),
                    text,
                    sum(char["size"] for char in row) / len(row),
                )
            )
    return lines


def _joined(row: Sequence[dict]) -> str:
    """Return a row's text, with a space where there is a gap between characters."""
    text = row[0]["text"]
    for before, char in zip(row, row[1:]):
        size = max(before["size"], char["size"], 6.0)
        gap = char["x0"] - before["x1"]
        text += (" " if gap > max(1.2, size * 0.25) else "") + char["text"]
    return " ".join(text.split())


def _reads_like_prose(text: str) -> bool:
    """Return False for captions, table rows, and the labels of a plot."""
    if re.match(r"(?:Table|Figure|Listing|Algorithm)\s+\d|\d|[\d.,%~$×+−–—<>=/()\\s-]+$", text):
        return False
    if text.startswith(_LABELS):
        return True
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", text)
    digits = sum(char.isdigit() for char in text)
    # A sentence has words in lowercase. An axis such as "Mon 20 Tue 21 Wed 22" does not.
    has_lowercase_word = any(word[0].islower() for word in words)
    return len(words) >= 7 and digits <= len(text) * 0.35 and has_lowercase_word


def _is_table_row(line: Strip, bottom: Strip, rules: Sequence[Strip]) -> bool:
    """Return True if another ruled line follows the text, so the table goes on."""
    for rule in rules:
        needed = max(80.0, min(rule.x1 - rule.x0, bottom.x1 - bottom.x0) * 0.55)
        if (
            rule.top > bottom.top + 1.0
            and rule.overlap(bottom) >= needed
            and line.top < rule.top <= line.top + 90.0
        ):
            return True
    return False


def _crowded(sheet: Any) -> Iterator[tuple[float, str]]:
    """Yield the gap and the text below each table that has too little space."""
    rules = _rules(sheet)
    bottoms = list(_table_bottoms(rules))
    lines = _text_lines(sheet) if bottoms else []
    for bottom in bottoms:
        below = [
            line for line in lines if line.top > bottom.top + 0.5 and line.overlap(bottom) >= 20.0
        ]
        following: Optional[Strip] = min(below, key=lambda line: line.top, default=None)
        if (
            following is not None
            and following.top - bottom.top < _CLOSEST
            and following.size >= _SMALLEST_TEXT
            and _reads_like_prose(following.text)
            and not _is_table_row(following, bottom, rules)
        ):
            yield following.top - bottom.top, following.text[:80]


def faults(pdf: Path) -> Iterator[Finding]:
    """Yield one finding for all the crowded tables of a PDF."""
    import pdfplumber  # slow to import

    found = []
    with pdfplumber.open(pdf) as document:
        for number, sheet in enumerate(document.pages, 1):
            found += [(number, gap, text) for gap, text in _crowded(sheet)]
            sheet.close()  # otherwise every page read so far stays in memory
    if found:
        examples = "; ".join(
            f'sheet {number}: {gap:.1f}pt before "{text}"' for number, gap, text in found[:3]
        )
        message = (
            f"{len(found)} rendered table bottom rule(s) are followed by text with less than "
            f"{_CLOSEST:.1f}pt of spacing. Examples: {examples}"
        )
        yield counted(CODE, message, len(found), severity="warning")


def find(page: Page) -> Iterator[Finding]:
    """Report crowded tables in one PDF."""
    try:
        yield from faults(page.file)
    except ImportError:
        yield missing_package("pdfplumber")


CHECK = Check(
    group="pdf",
    name="table-spacing",
    report_name="pdf-table-spacing",
    description="Rendered PDF table/prose spacing scan",
    find=find,
    suffix=".pdf",
    binary=True,
)
