r"""Every symbol in math is a registered macro that the chapter may use.

Bad: ``$N/\beta$``, ``$\Bandwidth_{\text{disk}}$``. Good: ``$\DataVolume/\LinkBandwidth$``.

A chapter may use the macros on its volume's notation page and those in its own
``notation-local`` list. ``binder notation report <file>`` suggests a macro for each symbol.
"""

from __future__ import annotations

from typing import Iterator, Optional, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.notation.markdown import (
    NOTATION_PAGE,
    Math,
    local_symbols,
    page_math,
    table_symbols,
)
from binder.topics.notation.raw_symbols import (
    ADVICE,
    RawSymbol,
    candidates,
    raw_symbols,
)
from binder.topics.notation.symbols import GUIDE, registry


def find_in_volume(pages: Sequence[Page], volume: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each raw symbol once for each different piece of math on a page."""
    known = registry()
    for page in pages:
        seen = set()
        for math, raw in symbols_to_replace(page, declared_symbols(page, volume)):
            key = (raw.text, " ".join(math.text.split()))
            if key in seen:
                continue
            seen.add(key)
            options = ", ".join(
                f"\\{symbol.macro} ({symbol.meaning})"
                for symbol in candidates(math.text, raw, known)[:4]
            )
            yield (
                page,
                Finding(
                    line=math.line,
                    code="notation-strict-new-raw-symbol",
                    message=f"{raw.text} ({raw.kind}): {ADVICE[raw.kind]}",
                    context=math.text[:160],
                    suggestion=(
                        f"candidates: {options}"
                        if options
                        else f"register a symbol; see ./binder/binder notation report {page.path}"
                    ),
                ),
            )


def symbols_to_replace(
    page: Page, declared: Optional[set[str]]
) -> Iterator[tuple[Math, RawSymbol]]:
    """Yield every raw symbol on a page with the math it is in."""
    for math in page_math(page):
        for raw in raw_symbols(math.text, registry(), declared):
            yield math, raw


def declared_symbols(page: Page, volume: Sequence[Page]) -> Optional[set[str]]:
    """Return the macros a page may use, or None if it may use all of them.

    Quizzes define their own symbols, and the notation page defines the volume's.
    """
    notation = next((other for other in volume if other.path.endswith(NOTATION_PAGE)), None)
    if notation is None or page.path == notation.path or page.path.endswith(".json"):
        return None
    return set(table_symbols(notation)) | local_symbols(page)[1]


CHECK = Check(
    group="notation",
    name="strict",
    report_name="notation-strict",
    description="Every symbol in math is a registered macro",
    find_in_volume=find_in_volume,
    note="every symbol in math is a registered macro the chapter may use",
    guide=GUIDE,
    suffix=(".qmd", "_quizzes.json"),
    skip=("/_build/", "/shared/"),
)
