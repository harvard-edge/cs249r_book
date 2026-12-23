"""Every string a LEGO cell exports is displayed somewhere on the page.

Bad, when nothing on the page uses ``TrainingCost.total_str``:

    class TrainingCost:
        # ┌── 4. OUTPUT ──
        total_str = fmt_usd(total)

A LEGO class with no OUTPUT stage is reported too.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import Cell, cells, stage

_CLASS = re.compile(r"^class\s+([A-Za-z_]\w*)", re.MULTILINE)
_ATTRIBUTE = re.compile(r"(?<=\w\.)\w+")  # "a_str" in "TrainingCost.a_str"
_ASSIGNMENT = re.compile(r"\s*([A-Za-z_]\w*)\s*=")


def _output(cell: Cell) -> list[tuple[int, str]]:
    """Return the numbered lines of the cell's OUTPUT stage."""
    found, inside = [], False
    for number, line in cell.numbered():
        if stage(line) is not None:
            inside = stage(line) == 4
        elif inside:
            found.append((number, line))
    return found


def _exports(output: list[tuple[int, str]]) -> Iterator[tuple[int, str, str]]:
    """Yield (line number, name, line) for each assignment, ignoring arguments of wrapped calls."""
    depth = 0
    for number, line in output:
        match = _ASSIGNMENT.match(line) if depth == 0 else None
        if match and not match[1].startswith("_") and match[1] != "RS":
            yield number, match[1], line
        opened = sum(map(line.count, "([")) - sum(map(line.count, ")]"))
        depth = max(0, depth + opened)


def find(page: Page) -> Iterator[Finding]:
    """Report LEGO classes without an OUTPUT stage, and exports that nothing uses."""
    displayed = set(_ATTRIBUTE.findall(page.text))
    for cell in cells(page):
        stages = {stage(line) for _, line in cell.numbered()}
        owner = _CLASS.search(cell.source)
        if not owner or ("LEGO" not in cell.source and 1 not in stages):
            continue
        if 4 not in stages:
            yield Finding(
                line=cell.line,
                code="lego_output_missing",
                message=(
                    f"LEGO block class `{owner[1]}` is missing a `# ... 4. OUTPUT` section. "
                    "Every exported prose value should live in that section."
                ),
            )
            continue
        output = _output(cell)
        for number, name, line in _exports(output):
            feeds_another = sum(text.count(name) for _, text in output) > 1
            if name not in displayed and not feeds_another:
                yield Finding(
                    line=number,
                    code="lego_dead_code",
                    message=f"Exported LEGO variable `{owner[1]}.{name}` is never used in prose.",
                    context=line.strip()[:160],
                )


CHECK = Check(
    group="code",
    name="lego-dead-code",
    report_name="lego-dead-code",
    description="LEGO variables defined but never referenced",
    find=find,
    note="LEGO variables defined but never referenced",
)
