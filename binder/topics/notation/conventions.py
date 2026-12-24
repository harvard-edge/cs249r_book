r"""Registry entries are well formed, used by the book, and compiled for LaTeX.

Bad: an entry with a missing field, one that no chapter uses, or an entry
added without running ``python3 binder/tools/notation/build_notation.py``.

The last two need the whole book, so a run on part of it reports only the first.
"""

from __future__ import annotations

import re
from typing import Iterator, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.notation.markdown import NOTATION_PAGE
from binder.topics.notation.symbols import (
    DATA,
    GUIDE,
    IRON_LAW,
    notation_class,
    registry,
)

COMPILED = "shared/_includes/_macros.tex"


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report problems with the registry, given the chapters that use it."""
    notation = notation_class()
    from mlsysim.notation.types import convention_problems

    for entry in notation.list():
        if problems := list(convention_problems(entry)):
            yield (
                _data_file(entry.domain),
                Finding(
                    line=1,
                    code="notation-convention",
                    message=f"{entry.macro}: {'; '.join(problems)}",
                ),
            )
    compiled = next((page for page in pages if page.path.endswith(COMPILED)), None)
    if compiled:
        yield from _unused(pages)
        yield from _not_compiled(compiled)


def _unused(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report the symbols that no chapter uses."""
    known, used = registry(), set(IRON_LAW)
    for page in pages:
        if not page.path.endswith((NOTATION_PAGE, COMPILED)):
            text = re.sub(r"(?m)^notation-local:\s*\[.*?\]\s*$", "", page.text)
            used |= {known.canonical(name) for name in re.findall(r"\\([A-Z][A-Za-z0-9]*)", text)}
    for name, symbol in known.symbols.items():
        if name not in used:
            page = _data_file(symbol.domain)
            yield (
                page,
                Finding(
                    line=1,
                    code="notation-registry-unused",
                    message=f"\\{name} is registered but no chapter uses it",
                    suggestion=f"Remove \\{name} from {page.path} and run `python3 binder/tools/notation/build_notation.py`",
                ),
            )


def _not_compiled(compiled: Page) -> Iterator[tuple[Page, Finding]]:
    """Report a difference between the registry and the macros that LaTeX reads."""
    known = registry()
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z0-9]+)\}", compiled.text))
    different = defined ^ {*known.symbols, *known.aliases, "Glyph"}
    if different:
        yield (
            compiled,
            Finding(
                line=1,
                code="notation-macros-unsynced",
                message=(
                    f"_macros.tex is out of sync with {DATA}/*.yaml "
                    f"(e.g., {', '.join(sorted(different)[:5])})"
                ),
                suggestion=(
                    "Run `python3 binder/tools/notation/build_notation.py` and "
                    "`python3 binder/tools/notation/generate_notation_stub.py`"
                ),
            ),
        )


def _data_file(domain: str) -> Page:
    """Return the page to report a problem with an entry on."""
    return Page(f"{DATA}/{domain}.yaml", "")


CHECK = Check(
    group="notation",
    name="conventions",
    report_name="notation-conventions",
    description="Registry entries are well formed and used in the book",
    find_across=find_across,
    note="every registry entry follows the naming rules, is used, and is compiled",
    guide=GUIDE,
    suffix=(".qmd", "_macros.tex"),
    skip=("/_build/",),
)
