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
from binder.cli.core.rule_files import rule_data
from binder.topics.check import Check, Finding, Page

RULES_FILE = "prose_rules.yaml"
_DOUBLED = re.compile(r"\b([A-Za-z][A-Za-z/%$.\-]{0,18})\s+\1\b")
_DEFAULT_ALLOWED = frozenset({"had", "that", "no", "very", "long", "many", "s", "d", "t", "the"})
_TABLE = ("|", ":--", "---")


def _allowed_words() -> frozenset[str]:
    section = rule_data(RULES_FILE).get("doubled_words_ok")
    if isinstance(section, dict) and isinstance(section.get("rendered_prose"), list):
        return frozenset(str(w).lower() for w in section["rendered_prose"])
    return _DEFAULT_ALLOWED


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
        allowed = _allowed_words()
        for match in _DOUBLED.finditer(prose):
            if match[1].lower() not in allowed:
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
    rule_file=RULES_FILE,
    default=False,
)
