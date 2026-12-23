"""Bold marks a definition, and each term is defined once per volume.

Bad::

    The memory wall\\index{Memory wall!definition} limits speed.
    We use **Apache Arrow**\\index{Apache Arrow!format} here.

Good::

    The **memory wall**\\index{Memory wall!definition} limits speed.
    We use Apache Arrow\\index{Apache Arrow!format} here.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterator, Sequence

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.index.markdown import UNINDEXED_PAGES

_DEFINITION = re.compile(r"\\index\{([^}]+)!definition\}")
_TAGS_AT_END = re.compile(r"(?:\s*\\index\{[^}]+\})*\s*$")
_BOLD_AT_END = re.compile(r"(?:\*{2,3}[^*]+\*{2,3}|\])\s*$")
_BOLD_WITH_TAGS = re.compile(r"\*\*([^*]+)\*\*(?:\s*\\index\{([^}]+)\})+")
# Bold that labels something instead of defining a term: captions, footnotes, "**Role**:".
_LABEL = re.compile(
    r"^(?::|\[\^|(?:[\*\-\d\.]+\s+)?\*\*[^*]+\*\*(?:\s*\\index\{[^}]+\})*:)|(?:fig|tbl|lst)-cap="
)


def find_in_volume(pages: Sequence[Page], volume: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report definitions without bold, repeated definitions, and bold non-definitions."""
    defined: dict[str, list[tuple[Page, int]]] = defaultdict(list)
    for page in volume:
        for number, line in lines_outside_code(page.lines):
            for match in _DEFINITION.finditer(line):
                defined[_term(match)].append((page, number))
    for page in pages:
        for number, line in lines_outside_code(page.lines):
            text = line.strip()
            if text.startswith(("|", "#")):
                continue
            for match in _DEFINITION.finditer(line):
                if not _BOLD_AT_END.search(_TAGS_AT_END.sub("", line[: match.start()])):
                    yield page, _missing_bold(number, match[1])
                first, first_line = defined[_term(match)][0]
                if (first.path, first_line) != (page.path, number):
                    yield page, Finding(
                        number,
                        "dup_definition",
                        f"Duplicate formal definition of '{_term(match)}' "
                        f"(first defined at {first.path}:{first_line})",
                    )
            if not _LABEL.search(text):
                yield from ((page, found) for found in _bold_without_definition(number, line))


def _term(match: re.Match[str]) -> str:
    """Return the defined term as printed."""
    return match[1].split("@")[-1].strip()


def _missing_bold(number: int, term: str) -> Finding:
    """Describe a definition entry that follows plain text."""
    return Finding(
        number,
        "def_missing_bold",
        f"\\index{{{term}!definition}} in body prose not preceded by bold term "
        "(**Term** or ***Term***)",
    )


def _bold_without_definition(number: int, line: str) -> Iterator[Finding]:
    """Yield bold terms whose index entries are not definitions."""
    for match in _BOLD_WITH_TAGS.finditer(line):
        keys = re.findall(r"\\index\{([^}]+)\}", match[0])
        if not any("!definition" in key or "!appendix refresher" in key for key in keys):
            yield Finding(
                number,
                "bold_index_not_def",
                f"**{match[1].strip()}** has index tag '\\index{{{keys[0]}}}' without !definition",
            )


CHECK = Check(
    group="index",
    name="bold-definitions",
    report_name="bold-definitions",
    description="\\index{!definition} bold co-location and uniqueness per emphasis-bold.md",
    find_in_volume=find_in_volume,
    note="body-prose bold ⟺ \\index{!definition} co-location and uniqueness per emphasis-bold.md",
    skip=UNINDEXED_PAGES,
    default=False,
)
