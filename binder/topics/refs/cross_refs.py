"""No citation sits in a LaTeX or raw HTML block, where Pandoc does not read it.

Bad: ``[@smith2020]`` inside a ``{.tikz}`` block prints as typed. Good: cite the source
in the caption.
"""

from __future__ import annotations

import re
from dataclasses import replace
from functools import partial
from typing import Any, Iterator, Mapping

from binder.cli.core.citations import CITATION_BRACKET_PATTERN
from binder.topics.check import Check, Finding, Page

_BLOCK = re.compile(r"```\{([^}]+)\}(.*?)```", re.DOTALL)
_CLASS = re.compile(r"\.([A-Za-z][A-Za-z0-9_-]*)")
_RAW = re.compile(r"=(html|latex|tex)", re.IGNORECASE)


def find(page: Page, code: bool = True, raw: bool = True) -> Iterator[Finding]:
    """Report each bracketed citation in a code block, a raw block, or both."""
    for block in _BLOCK.finditer(page.text):
        raw_type, language = _RAW.fullmatch(block[1]), _CLASS.search(block[1])
        if raw_type:
            name, place = "citation_in_raw", f"raw {raw_type[1].lower()} block"
        elif language and language[1].lower() in ("tikz", "latex", "tex"):
            name, place = "citation_in_code", f".{language[1].lower()} code block"
        else:
            continue
        if not (raw if raw_type else code):
            continue
        for citation in CITATION_BRACKET_PATTERN.finditer(block[2]):
            line = page.text.count("\n", 0, block.start(2) + citation.start()) + 1
            yield Finding(
                line=line,
                code=name,
                message=f"Citation in {place} will not be processed",
                context=page.lines[line - 1].strip()[:160],
            )


def _with_options(options: Mapping[str, Any]) -> Check:
    """Read one kind of block, with ``--citations-in-code`` or ``--citations-in-raw``."""
    code, raw = bool(options.get("citations_in_code")), bool(options.get("citations_in_raw"))
    if code == raw:
        return CHECK
    return IN_CODE if code else IN_RAW


CHECK = Check(
    group="refs",
    name="cross-refs",
    report_name="refs",
    description="Validate citation/reference placement in raw/code blocks",
    find=find,
    note="no citations inside LaTeX, TikZ, or raw HTML blocks",
    with_options=_with_options,
)
IN_CODE = replace(CHECK, find=partial(find, raw=False))
IN_RAW = replace(CHECK, find=partial(find, code=False))
