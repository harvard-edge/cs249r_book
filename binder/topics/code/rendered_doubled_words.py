"""A value does not repeat the word that follows it.

Bad, when the value is already "8.3 FPS", because the reader sees "8.3 FPS FPS":

    `{python} MobileNet.fps_str` FPS

The page's text holds one "FPS", so this check runs the cells and reads the filled-in
sentence. `lego_prose_units.py` finds most of these without running anything.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.cell_exec import filled_in_lines, plain_prose
from binder.topics.check import Check, Finding, Page

_DOUBLED = re.compile(r"\b([A-Za-z][A-Za-z/%$.\-]{0,18})\s+\1\b")
_ALLOWED = {"had", "that", "no", "very", "long", "many", "s", "d", "t", "the"}
_TABLE = ("|", ":--", "---")


def find(page: Page) -> Iterator[Finding]:
    """Report doubled words in sentences with their values filled in."""
    try:
        lines = list(filled_in_lines(page.lines))
    except RuntimeError:
        return  # a cell failed, which exec reports
    for number, _, text in lines:
        prose = plain_prose(text)
        if prose.startswith(_TABLE):
            continue
        for match in _DOUBLED.finditer(prose):
            if match[1].lower() not in _ALLOWED:
                yield Finding(
                    line=number,
                    code="rendered_doubled_word",
                    message=f"doubled '{match[1]}' after substitution",
                    context=prose[max(0, match.start() - 50) : match.end() + 25].strip(),
                )


CHECK = Check(
    group="code",
    name="rendered-doubled-words",
    report_name="rendered-doubled-words",
    description="doubled words in substituted prose",
    find=find,
    note="doubled words visible only after {python} substitution (executes cells; no Quarto build)",
    default=False,
)
