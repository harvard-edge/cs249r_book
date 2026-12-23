"""A figure or table appears near the text that first cites it.

Reported: a float that no text cites, one more than 30 lines after its first citation
(code cells do not count), and one more than 10 lines before it. A late float is fine if
some other citation is close to it.

This check does not run by default. The copyeditor moves figures to balance printed
pages, which breaks these distances on purpose.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.figures.markdown import CodeCell, code_cells

LINES_AFTER = 30
LINES_BEFORE = 10

_FLOAT_DIV = re.compile(r":::\s*\{[^}]*#((?:fig|tbl)-[\w-]+)")
_OTHER_FLOATS = (
    re.compile(r"!\[.*?\]\(.*?\)\s*\{[^}]*#((?:fig|tbl)-[\w-]+)"),
    re.compile(r"^:\s+.*\{[^}]*#((?:fig|tbl)-[\w-]+)"),
)
_DIV_CLOSING = re.compile(r"^:{3,}\s*$")
_CITATION = re.compile(r"@(fig|tbl)(-[\w-]+)", re.IGNORECASE)


def find(page: Page) -> Iterator[Finding]:
    """Report floats that are not cited, or are far from their first citation."""
    cells = list(code_cells(page))
    floats, citations = _floats_and_citations(page, cells)
    for label, line in sorted(floats.items()):
        cited = citations.get(label)
        if not cited:
            kind = "Figure" if label.startswith("fig-") else "Table"
            yield _warning(
                line, "orphan_float", label, f"{kind} {label} defined but never referenced"
            )
            continue
        place = f"{label} defined at L{line}, first referenced at L{cited[0]}"
        distance = line - cited[0] - _code_lines(cells, cited[0], line)
        nearest = line - min(cited, key=lambda other: abs(line - other))
        if distance > LINES_AFTER and not -LINES_BEFORE <= nearest <= LINES_AFTER:
            yield _warning(line, "late_float", label, f"{place} (too far after mention)")
        elif distance < -LINES_BEFORE:
            yield _warning(line, "early_float", label, f"{place} (appears before mention)")


def _floats_and_citations(
    page: Page, cells: list[CodeCell]
) -> tuple[dict[str, int], dict[str, list[int]]]:
    """Return the line of each float, and the lines that cite each label."""
    floats: dict[str, int] = {}
    citations: dict[str, list[int]] = defaultdict(list)
    cell_at = {number: cell for cell in cells for number in range(cell.start, cell.end + 1)}
    inside: Optional[str] = None  # the float div we are in
    for number, line in enumerate(page.lines, 1):
        if number in cell_at:
            label = cell_at[number].options.get("label", "")
            if label.startswith(("fig-", "tbl-")):
                floats.setdefault(label, cell_at[number].start)
            continue
        if match := _FLOAT_DIV.search(line):
            inside = match[1]
            floats.setdefault(inside, number)
        for pattern in _OTHER_FLOATS:
            if match := pattern.search(line):
                floats.setdefault(match[1], number)
        if _DIV_CLOSING.match(line.strip()):
            inside = None
        if "fig-cap=" in line or "fig-alt=" in line:
            continue
        for kind, name in _CITATION.findall(line):
            label = kind.lower() + name
            if label != inside:
                citations[label].append(number)
    return floats, citations


def _code_lines(cells: list[CodeCell], start: int, end: int) -> int:
    """Count the lines from ``start`` to ``end`` that are in code cells."""
    return sum(max(0, min(end, cell.end) - max(start, cell.start) + 1) for cell in cells)


def _warning(line: int, code: str, label: str, message: str) -> Finding:
    """Build a finding that does not fail the build."""
    return Finding(line=line, code=code, message=message, context=label, severity="warning")


CHECK = Check(
    group="figures",
    name="flow",
    report_name="float-flow",
    description="Audit figure/table placement relative to first reference",
    find=find,
    note="figures and tables near their first citation",
    default=False,
)
