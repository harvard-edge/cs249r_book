"""A LEGO cell holds one class, and all four stages are inside it.

Bad, because the inputs become global names that a later cell can overwrite:

    # ┌── LEGO ──
    # ┌── 1. LOAD ──
    rate = 3
    class TrainingCost:

Good:

    # ┌── LEGO ──
    class TrainingCost:
        # ┌── 1. LOAD ──
        rate = 3
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import Cell, cells, stage

_BANNER = re.compile(r"#\s*┌──\s*LEGO", re.IGNORECASE)
_FIGURE = re.compile(r"#\|\s*label:\s*fig-|plt\.show\(|fig,\s*ax\s*=")


def _problems(cell: Cell) -> Iterator[Finding]:
    """Yield what is wrong with how one cell is laid out."""
    classes = cell.classes()
    if not classes:
        # A cell that does not parse has no classes either; python-syntax reports it.
        has_code = bool(cell.tree().body) or not cell.source.strip()
        if has_code and _BANNER.search(cell.source) and not _FIGURE.search(cell.source):
            yield Finding(
                line=cell.line,
                code="lego_banner_no_class",
                message=(
                    "Cell carries '# ┌── LEGO' banner but defines no class. Wrap logic in a "
                    "dedicated LEGO class or replace with appropriate block header."
                ),
            )
        return
    if len(classes) > 1:
        names = ", ".join(f"'{node.name}'" for node in classes)
        yield Finding(
            line=cell.line + classes[1].lineno,
            code="lego_multi_class",
            message=(
                f"Cell defines {len(classes)} classes ({names}). One cell teaches one concept, "
                "so split it into separate cells."
            ),
        )
    first = classes[0]
    above = [stage(line) for _, line in cell.numbered()][: first.lineno - 1]
    if early := [number for number in above if number in (1, 2, 3)]:
        yield Finding(
            line=cell.line + first.lineno,
            code="lego_inverted_cell",
            message=(
                f"'class {first.name}' is declared after stage {early[0]}. Open the class right "
                "after the comment header, so that no stage leaves names outside it."
            ),
        )


def find(page: Page) -> Iterator[Finding]:
    """Report LEGO cells with no class, several classes, or stages outside the class."""
    for cell in cells(page):
        yield from _problems(cell)


CHECK = Check(
    group="code",
    name="lego-cell-architecture",
    report_name="lego-cell-architecture",
    description="LEGO cell architecture scan",
    find=find,
    note="single-class and class-first placement invariants",
    default=False,
)
