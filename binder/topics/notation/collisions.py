r"""Two symbols that look alike never appear in the same section.

Bad: a section with ``\BatchSize`` and ``\GemmRightOperand``, which both print as B.

Pairs that may share a letter are listed under ``same_glyph_ok`` in ``vocabulary.yaml``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.notation.markdown import NOTATION_PAGE, page_math, sections
from binder.topics.notation.symbols import GUIDE, registry


def find(page: Page) -> Iterator[Finding]:
    """Report each set of macros that a section shows as the same letter."""
    known = registry()
    is_quiz = page.path.endswith(".json")
    # Each derivation in an appendix keeps the notation of the chapter it serves.
    level = 3 if "/backmatter/appendix_" in "/" + page.path else 2
    headings = [] if is_quiz else sections(page, level)
    lines: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for math in page_math(page):
        if is_quiz:
            section = "/".join(math.section.split("/")[:2])
        else:
            section = headings[math.line - 1]
        for name in re.findall(r"\\([A-Za-z]+)", math.text):
            if name in known:
                macro = known.canonical(name)
                lines[section, known.appearance(macro)].setdefault(macro, math.line)
    for (section, latex), macros in sorted(lines.items()):
        pairs = map(frozenset, combinations(macros, 2))
        if any(pair not in known.may_look_alike for pair in pairs):
            yield Finding(
                line=min(macros.values()),
                code="notation-glyph-collision",
                message=(
                    f"{', '.join(chr(92) + macro for macro in sorted(macros))} all render "
                    f"${latex}$ in the section '{section[:60]}': a reader sees one letter "
                    "mean two things"
                ),
                suggestion=(
                    "give one of them a distinguishing subscript (a new entry), "
                    "or use one meaning here"
                ),
            )


CHECK = Check(
    group="notation",
    name="collisions",
    report_name="notation-collisions",
    description="No section uses two symbols that look alike",
    find=find,
    note="one letter has one meaning in each section",
    guide=GUIDE,
    suffix=(".qmd", "_quizzes.json"),
    skip=("/_build/", "/shared/", f"/{NOTATION_PAGE}", "/glossary/glossary.qmd"),
)
