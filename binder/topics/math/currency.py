r"""Prices use a dollar sign, and ``fmt_usd`` writes it.

Bad: ``USD 30K``, ``fmt(cost, prefix="$")``. Good: ``\$30K``, ``fmt_usd(cost)``.
The notation page defines USD once. Quiz files and figure labels follow the same rule.
"""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import split_cells

NOTATION_PAGE = "_includes/_notation_core_tail.qmd"
DEFINITION = (
    "*   Currency: Dollar amounts use the dollar sign (`$`); unless otherwise "
    "noted, dollar-denominated costs are U.S. dollars (USD)."
)
# Generated files, and data that readers never see. Data packages name units in ISO codes.
NOT_READER_TEXT = (
    "/.quarto/", "/_build/", "/__pycache__/", "/.venv/", "/venv/", "/node_modules/", "_files/",
    "/config/", "/datapackage.json", "/epoch_sustainability_manifest.json",
)

_USD = re.compile(r"\bUSD\b")
_DOLLAR_IN_FMT = re.compile(r"(prefix|suffix)\s*=\s*(['\"])[^'\"]*\$[^'\"]*\2")
_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)


def find(page: Page) -> Iterator[Finding]:
    """Report ``USD`` outside cells, and dollar signs passed to a formatter."""
    file = PurePath(page.path)
    if file.suffix == ".svg":
        lines = list(enumerate(_COMMENT.sub(_keep_newlines, page.text).splitlines(), 1))
    else:
        lines = split_cells(page)[1]
    may_define = file.name == "notation.qmd" or page.path.endswith(NOTATION_PAGE)
    for number, line in lines:
        if may_define and line.strip() == DEFINITION:
            continue
        for _ in _USD.finditer(line):
            yield Finding(
                line=number,
                code="currency_usd_literal",
                message=(
                    "Use `$` for dollar amounts; `USD` is defined once in the notation file."
                ),
                context=line.strip()[:180],
                suggestion=(
                    "Render dollar amounts with `fmt_usd(value, ...)` (escapes `$` "
                    "automatically); for plain prose use `$`. Keep the currency-code "
                    f"definition only in books/shared/{NOTATION_PAGE}."
                ),
            )
    if file.suffix == ".qmd":
        yield from _dollar_signs_in_formatters(page)


def _dollar_signs_in_formatters(page: Page) -> Iterator[Finding]:
    """Report ``prefix=`` and ``suffix=`` values that contain a dollar sign."""
    for number, line in enumerate(page.lines, 1):
        for match in _DOLLAR_IN_FMT.finditer(line):
            yield Finding(
                line=number,
                code="currency_fmt_prefix_suffix",
                message=(
                    f"Currency in a `{match[1]}=` formatter argument is no longer allowed; "
                    "route all dollar amounts through `fmt_usd()`, which owns the escaped `$`."
                ),
                context=line.strip()[:180],
                suggestion=(
                    'Replace `fmt(value, ..., prefix="$")` / `prefix="\\\\$"` with '
                    "`fmt_usd(value, ...)`. Use `approx=True` for `~$`, and "
                    '`suffix="M"`/`"/GB"` for scale or rate labels (no `$` in the suffix).'
                ),
            )


def _keep_newlines(match: re.Match[str]) -> str:
    """Return only the newlines of a match, so that later line numbers stay right."""
    return "\n" * match[0].count("\n")


CHECK = Check(
    group="numbers",
    name="currency",
    report_name="currency",
    description="Use $ in content; define USD once in notation",
    find=find,
    note="use $ in content; USD defined once in notation",
    suffix=(".qmd", ".json", ".svg"),
    skip=NOT_READER_TEXT,
)
