r"""The four notation pages agree with each other.

Bad: ``\Latency`` is "Latency" in Volume I and "Network delay" in Volume II, one page
defines a symbol twice, or a page leaves out a symbol of the iron law.

Volume I sets the core. A row in another volume may differ if it mentions the core.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.notation.markdown import NOTATION_PAGE
from binder.topics.notation.symbols import IRON_LAW

CORE = "vol1"


@dataclass(frozen=True)
class _Row:
    line: int
    symbol: str
    meaning: str
    text: str


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Compare every row that defines a symbol."""
    tables = {page.path: _definitions(page) for page in pages}
    core = next((rows for path, rows in tables.items() if CORE in path.split("/")), {})
    for page in pages:
        for symbol, rows in tables[page.path].items():
            if len(rows) > 1:
                yield page, _defined_twice(symbol, rows)
            if CORE not in page.path.split("/"):
                for finding in _redefined(rows, {row.meaning for row in core.get(symbol, ())}):
                    yield page, finding
        for macro, latex in IRON_LAW.items():
            if not {f"\\{macro}", latex} & tables[page.path].keys():
                yield (
                    page,
                    Finding(
                        line=1,
                        code="notation-registry-core-missing",
                        message=f"Iron law symbol $\\{macro}$ is missing from this notation page",
                        suggestion=f"Add $\\{macro}$ to the iron law table",
                    ),
                )


def _defined_twice(symbol: str, rows: list[_Row]) -> Finding:
    """Describe a symbol with more than one row on a page."""
    meanings = sorted({row.meaning for row in rows})
    if len(meanings) > 1:
        return Finding(
            line=rows[-1].line,
            code="notation-registry-duplicate",
            message=f"${symbol}$ is defined {len(meanings)} different ways: {' | '.join(meanings)}",
        )
    return Finding(
        line=rows[-1].line,
        code="notation-registry-repeated-row",
        message=(
            f"The row for ${symbol}$ appears {len(rows)} times "
            f"(lines {', '.join(str(row.line) for row in rows)})"
        ),
        suggestion="Remove the duplicate rows.",
    )


def _redefined(rows: list[_Row], core: set[str]) -> Iterator[Finding]:
    """Report the rows that give a core symbol another meaning."""
    for row in rows:
        if core and row.meaning not in core and "core" not in row.text.lower():
            yield Finding(
                line=row.line,
                code="notation-registry-core-redefined",
                message=(
                    f"${row.symbol}$ is a core symbol ({' | '.join(sorted(core))}); "
                    f"this page redefines it as '{row.meaning}'"
                ),
                suggestion=(
                    "Use the core meaning, choose another symbol, "
                    "or say in the row that it is the core's quantity."
                ),
            )


def _definitions(page: Page) -> dict[str, list[_Row]]:
    """Return the rows for each symbol, from tables with a "Definition" column.

    A section whose heading says "(local)" is skipped.
    """
    found = defaultdict(list)
    section, header = "", []
    for number, line in enumerate(page.lines, 1):
        if line.startswith("#"):
            section, header = line, []
        elif not line.startswith("|"):
            header = [] if line.strip() else header
        else:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if re.match(r":?-+", cells[0]):
                continue
            if not header:
                header = [_plain(cell) for cell in cells]
                continue
            row = dict(zip(header, cells))
            meaning = _plain(row.get("definition", ""))
            if meaning and "(local)" not in section.lower():
                for math in re.findall(r"\$([^$]+)\$", row.get("symbol", cells[0])):
                    symbol = re.sub(r"\s+", "", math)
                    found[symbol].append(_Row(number, symbol, meaning, line))
    return found


def _plain(cell: str) -> str:
    """Return a cell in lower case without Markdown marks."""
    return " ".join(re.sub(r"[*$]", "", cell.lower()).split())


CHECK = Check(
    group="notation",
    name="registry",
    report_name="notation-registry",
    description="The volumes' notation pages agree with each other",
    find_across=find_across,
    note="notation pages define each symbol once and give core symbols one meaning",
    suffix=NOTATION_PAGE.rsplit("/", 1)[-1],
    skip=("/_build/",),
)
