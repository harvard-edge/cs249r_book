r"""A volume's notation page lists the symbols its chapters use, and no others.

Bad: a chapter uses ``\QueueLength``, which has no row; or a row that no chapter uses.

A symbol that only one chapter uses goes in that chapter's front matter instead:
``notation-local: [\QueueLength]``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterator, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.notation.markdown import (
    NOTATION_PAGE,
    local_symbols,
    table_symbols,
    without_front_matter,
    without_symbol_columns,
)
from binder.topics.notation.symbols import DATA, IRON_LAW, registry


def find_in_volume(pages: Sequence[Page], volume: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Compare the notation page with the chapters, and each chapter with its own list."""
    notation = next((page for page in volume if page.path.endswith(NOTATION_PAGE)), None)
    if notation is None:
        return
    known = registry()
    rows = {
        known.canonical(name): line
        for name, line in table_symbols(notation).items()
        if name in known
    }
    for page in pages:
        for finding in _local_list(page, rows):
            yield page, finding
    everything = any(page.path == notation.path for page in pages)
    yield from _missing_rows(notation, volume if everything else pages, rows)
    if everything:
        chapters = [page for page in volume if page.path != notation.path]
        yield from _unused_rows(notation, chapters, rows)


def _missing_rows(
    notation: Page, pages: Sequence[Page], rows: dict[str, int]
) -> Iterator[tuple[Page, Finding]]:
    """Report the symbols that ``pages`` use and the notation page does not list."""
    total: Counter[str] = Counter()
    first: dict[str, str] = {}
    for page in pages:
        text = without_symbol_columns(page) if page.path == notation.path else page
        local = _local(page)
        for name, lines in _uses(text).items():
            if name not in rows and name not in local:
                total[name] += len(lines)
                first.setdefault(name, f"{page.path}:{lines[0]}")
    for name in sorted(total):
        yield (
            notation,
            Finding(
                line=1,
                code="notation-coverage-missing",
                message=(
                    f"Macro \\{name} is used {total[name]} times (first at {first[name]}) "
                    "but is missing from the notation table"
                ),
                suggestion=f"Add a row for \\{name} to {notation.path}",
            ),
        )


def _unused_rows(
    notation: Page, chapters: Sequence[Page], rows: dict[str, int]
) -> Iterator[tuple[Page, Finding]]:
    """Report the rows that no chapter needs."""
    used = {name for page in chapters for name in _uses(page).keys() - _local(page)}
    for name in sorted(rows.keys() - used - IRON_LAW.keys()):
        yield (
            notation,
            Finding(
                line=rows[name],
                code="notation-coverage-unused",
                message=f"Macro \\{name} is in the notation table but no chapter uses it",
                suggestion=f"Remove the row for \\{name} from {notation.path}",
            ),
        )


def _local_list(page: Page, rows: dict[str, int]) -> Iterator[Finding]:
    """Report problems with a chapter's ``notation-local`` list."""
    known, used = registry(), _uses(page)
    line, _ = local_symbols(page)
    for name in sorted(_local(page)):
        if name not in known:
            yield Finding(
                line=line,
                code="notation-local-unknown",
                message=f"Macro \\{name} in notation-local is not registered",
                suggestion=f"Register \\{name} in {DATA}/*.yaml or remove it from notation-local",
            )
            continue
        if name in rows:
            yield Finding(
                line=line,
                code="notation-local-redundant",
                message=(
                    f"Macro \\{name} in notation-local is already in the volume's "
                    f"notation table (line {rows[name]})"
                ),
                suggestion=f"Remove \\{name} from notation-local",
            )
        if name not in used:
            yield Finding(
                line=line,
                code="notation-local-unused",
                message=f"Macro \\{name} is in notation-local but the chapter never uses it",
                suggestion=f"Remove \\{name} from notation-local",
            )


def _local(page: Page) -> set[str]:
    """Return the macros a page declares for itself."""
    return {registry().canonical(name) for name in local_symbols(page)[1]}


def _uses(page: Page) -> dict[str, list[int]]:
    """Return the lines on which a page uses each registered macro."""
    known = registry()
    found: dict[str, list[int]] = {}
    for number, line in without_front_matter(page):
        for name in re.findall(r"\\([A-Za-z]+)", line):
            if name in known:
                found.setdefault(known.canonical(name), []).append(number)
    return found


CHECK = Check(
    group="notation",
    name="coverage",
    report_name="notation-coverage",
    description="Notation tables list the symbols their volume uses",
    find_in_volume=find_in_volume,
    note="each volume's notation page lists the symbols its chapters use, and no others",
)
