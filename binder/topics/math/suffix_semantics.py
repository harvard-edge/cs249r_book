"""A formatter's name says what kind of value it writes.

Bad: ``fmt(x, suffix="%")``, ``fmt(x, suffix="M")``.
Good: ``fmt_percent(x)``, ``fmt_count(x, scale="M")``, and ``fmt(x, suffix=" ms")``.

A named formatter can reject a wrong value: ``fmt_percent`` refuses 10,000%.
"""

from __future__ import annotations

import ast
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import called_name, split_cells

_SCALE_WORDS = {"thousand": "K", "million": "M", "billion": "B", "trillion": "T"}
_RATES = {"QPS", "FPS", "tokens/s", "img/s", "images/s", "req/s", "samples/s"}


def find(page: Page) -> Iterator[Finding]:
    """Report ``suffix=`` values on ``fmt`` and ``fmt_int`` that have their own formatter."""
    for cell in split_cells(page)[0]:
        for node in ast.walk(cell.tree) if cell.tree else ():
            if called_name(node) not in ("fmt", "fmt_int"):
                continue
            for keyword in node.keywords:
                value = getattr(keyword.value, "value", None)
                if keyword.arg != "suffix" or not isinstance(value, str):
                    continue
                if better := _better_formatter(value):
                    yield Finding(
                        line=cell.page_line(node),
                        code=better[0],
                        message=(
                            f"{called_name(node)}(..., suffix={value!r}) encodes value-kind in a "
                            "free-text suffix. The kind belongs in the formatter name so its "
                            "domain guard applies."
                        ),
                        context=cell.lines[node.lineno - 1].strip()[:160],
                        suggestion=better[1],
                    )


def _better_formatter(suffix: str) -> Optional[tuple[str, str]]:
    """Return a code and a suggestion, or None for a plain unit such as ``ms``."""
    kind = suffix.strip()
    if kind in ("%", "percent"):
        return "percent_in_suffix", (
            "Use fmt_percent(ratio, style='prose'|'symbol'); pass the 0-1 ratio "
            "(divide an already-0-100 value by 100 at the source)."
        )
    if kind in ("percentage points", "percentage point", "pp"):
        return "pp_in_suffix", (
            "Use fmt_pp(points, style='prose'|'symbol') — percentage points are a 0-100 "
            "difference, distinct from a percent share."
        )
    if kind in _SCALE_WORDS.values():
        return "scale_glyph_in_suffix", (
            f"Use fmt_count(value, scale='{kind}') so the magnitude scale and glyph are "
            "declared together. (Currency uses fmt_usd.)"
        )
    if kind in _SCALE_WORDS:
        return "scale_word_in_suffix", (
            f"Use fmt_count(value, scale='{_SCALE_WORDS[kind]}', scale_style='word') so the "
            "magnitude scale and word are declared together."
        )
    if kind in _RATES:
        return "rate_in_suffix", (
            f"Use fmt_rate(value, '{kind}') so service-rate labels are allowlisted and "
            "checked by the formatter."
        )
    if kind == "x" or "×" in kind:
        return "multiplier_in_suffix", (
            "Use fmt_multiple(x) for the number and write the glyph in prose as $\\times$."
        )
    return None


CHECK = Check(
    group="math",
    name="suffix-semantics",
    report_name="fmt-semantic-suffix",
    description="Value-kind (percent/multiplier/pp/scale) must be a typed formatter",
    find=find,
    note="value-kind in suffix= must be a typed formatter",
    default=False,
)
