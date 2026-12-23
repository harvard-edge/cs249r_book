r"""Titles, captions, and alt text hold no LaTeX that prints as typed.

Bad: ``title="The $\alpha$ rule"``, ``fig-cap="10^{3} runs"``.
Good: ``title="The α rule"``, ``fig-cap="$10^{3}$ runs"``.

Quarto reads a callout title as plain text, so no math works there. Math works in a
caption between dollar signs. The figure pop-up also copies ``fig-cap`` as plain text;
``--include-lightbox`` reports math there as a warning.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Iterator, Mapping

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_COMMAND = re.compile(
    r"\\(?:times|frac|approx|alpha|beta|gamma|delta|epsilon|zeta|eta|theta|"
    r"iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|chi|psi|"
    r"omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega|"
    r"sqrt|sum|int|cdot|leq|geq|neq|partial|nabla|infty|"
    r"log|ln|exp|min|max|pm|mp|forall|exists|in|notin|to|gets|"  # codespell:ignore notin
    r"mapsto|rightarrow|Rightarrow|prod|equiv|sim|propto|"
    r"land|lor|neg|text|mathbf|mathit|mathcal|mathbb)\b"
)
_DOLLARS = re.compile(r"(?<!\\)\$([^\s$][^$\n]*?)(?<!\\)\$")
_BARE_SCRIPT = re.compile(r"(?<![A-Za-z0-9_])[\^_]\{[^}\n]{1,40}\}")

_TITLE = re.compile(r':::+\s*\{[^}]*\btitle\s*=\s*"([^"]*)"[^}]*\}\s*$')
_KEYS = "fig-cap|tbl-cap|lst-cap|fig-alt|tbl-alt"
_OPTION = re.compile(rf"\s*(?:\#\|\s*)?({_KEYS})\s*:\s*(.*?)\s*$")
_ATTRIBUTE = re.compile(rf'\b({_KEYS})\s*=\s*"([^"]*)"')


def find(page: Page) -> Iterator[Finding]:
    """Report LaTeX that would print as typed."""
    for number, line, key, value in _attributes(page):
        for code, message in _title_faults(value) if key == "title" else _caption_faults(key, value):
            yield Finding(number, code, message, line.strip()[:160])


def find_with_lightbox(page: Page) -> Iterator[Finding]:
    """Also report math in ``fig-cap``, which shows as LaTeX in the figure pop-up."""
    yield from find(page)
    for number, line, key, value in _attributes(page):
        if key == "fig-cap" and _has_math(value):
            yield Finding(
                line=number,
                code="fig_cap_lightbox_leak",
                message=(
                    "fig-cap contains `$...$` math — the caption renders fine, but Quarto's "
                    "lightbox copies this string into the `<img title>` tooltip with markdown "
                    "stripped, leaking raw LaTeX. Prefer Unicode for short fragments."
                ),
                context=line.strip()[:160],
                severity="warning",
            )


def _attributes(page: Page) -> Iterator[tuple[int, str, str, str]]:
    """Yield ``(number, line, key, value)`` for each title, caption, and alt text."""
    for number, line in lines_outside_code(page.lines):
        if title := _TITLE.match(line):
            yield number, line, "title", title[1]
        if option := _OPTION.match(line):
            yield number, line, option[1], _unquoted(option[2])
        for attribute in _ATTRIBUTE.finditer(line):
            yield number, line, attribute[1], attribute[2]


def _title_faults(value: str) -> Iterator[tuple[str, str]]:
    """Yield the code and message of each fault in a callout title."""
    if _has_math(value):
        yield "attr_title_math", (
            "callout title= contains $...$ — math is not parsed in attribute values; "
            "use Unicode (×, ³, α, β, ρ, …)"
        )
    elif _COMMAND.search(value):
        yield "attr_title_latex", (
            "callout title= contains a LaTeX command — markdown is not parsed in attribute "
            "values; use Unicode"
        )
    if _BARE_SCRIPT.search(value):
        yield "attr_title_brace", (
            "callout title= contains ^{...} or _{...} — use Unicode superscript/subscript (³, ₂, …)"
        )


def _caption_faults(key: str, value: str) -> Iterator[tuple[str, str]]:
    """Yield the code and message of each fault in a caption or alt text."""
    outside_math = _DOLLARS.sub(lambda m: " " if _is_math(m[1]) else m[0], value)
    if _BARE_SCRIPT.search(outside_math):
        yield f"{key.replace('-', '_')}_bare_brace", (
            f"{key} contains bare `^{{...}}` / `_{{...}}` outside `$...$` — "
            "wrap in `$...$` or use Unicode (³, ₂, …)"
        )


def _has_math(value: str) -> bool:
    """Return True if any text between dollar signs is math."""
    return any(_is_math(match[1]) for match in _DOLLARS.finditer(value))


def _is_math(text: str) -> bool:
    """Return False for the words between two prices, as in ``$500 beats ($100)``."""
    return not text[0].isdigit() or any(sign in text for sign in ("\\", "^{", "_{"))


def _unquoted(value: str) -> str:
    """Remove one pair of matching quotation marks."""
    quoted = len(value) >= 2 and value[0] == value[-1] and value[0] in "'\""
    return value[1:-1] if quoted else value


def _with_options(options: Mapping[str, Any]) -> Check:
    """Also read captions that open in a lightbox, with ``--include-lightbox``."""
    return WITH_LIGHTBOX if options.get("include_lightbox") else CHECK


CHECK = Check(
    group="math",
    name="attr-leaks",
    report_name="attr-leaks",
    description="LaTeX inside attribute strings (callout title=, fig-cap, tbl-cap, fig-alt, tbl-alt)",
    find=find,
    note="LaTeX in title=/fig-cap/tbl-cap/fig-alt/tbl-alt",
    with_options=_with_options,
)
WITH_LIGHTBOX = replace(CHECK, find=find_with_lightbox)
