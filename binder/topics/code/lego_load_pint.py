"""A physical input carries its unit.

Bad:

    server_power_value = 700

Good:

    server_power_value = Hardware.Cloud.H100.tdp
    server_power_value = 700 * watt

Counts, ratios, and percentages have no unit, so names such as ``gpu_count_value`` are exempt.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import Cell, cells, stage

_ASSIGNMENT = re.compile(r"\s+(\w+_value)\s*=\s*([\d_]+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:#.*)?$", re.I)
_HEADER = re.compile(r"#\s*[│┌].*LEGO|#\s*│\s*(?:Context|Goal|Scope|Show|How):")
_WITHOUT_UNIT = re.compile(
    r"(?:^|_)(?:count|ratio|pct|percent|speedup|factor|multiplier|fraction|util|utilization|qps|"
    r"photos|images|queries|tokens|samples|users|requests|servers|workers|gpus|nodes|flights|"
    r"employees|incidents)(?:_|$|\d)",
    re.IGNORECASE,
)
_RATE = re.compile(r"(?:^|_)rate(?:_|$)", re.IGNORECASE)
_RATE_WITH_UNIT = re.compile(
    r"cost|price|usd|hour|kwh|watt|mw|gb|mb|bps|flops|carbon|grid", re.IGNORECASE
)


def _is_lego(cell: Cell) -> bool:
    """Return True for a cell with a LEGO header or an OUTPUT stage."""
    return bool(_HEADER.search(cell.source)) or any(stage(n) == 4 for _, n in cell.numbered())


def _needs_unit(name: str) -> bool:
    """Return True if the name describes something with a physical unit."""
    if _WITHOUT_UNIT.search(name):
        return False
    return not _RATE.search(name) or bool(_RATE_WITH_UNIT.search(name))


def find(page: Page) -> Iterator[Finding]:
    """Report bare numbers assigned to physical ``*_value`` names."""
    for cell in filter(_is_lego, cells(page)):
        for number, line in cell.numbered():
            match = _ASSIGNMENT.match(line)
            if match and _needs_unit(match[1]):
                yield Finding(
                    line=number,
                    code="lego_load_pint",
                    message=f"bare number for physical {match[1]!r}: use ureg or the registry",
                    context=line.strip()[:120],
                )


CHECK = Check(
    group="code",
    name="lego-load-pint",
    report_name="lego-load-pint",
    description="LEGO pint LOAD lint",
    find=find,
    note="physical *_value assignments must use ureg/registry",
    default=False,
)
