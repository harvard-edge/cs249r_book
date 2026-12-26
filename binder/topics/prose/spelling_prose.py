"""Words in prose are spelled correctly.

Bad: ``the sequensse of tokens``. Good: ``the sequence of tokens``.

Names and terms that aspell does not know go in ``rules/spelling_allowlist.yaml``
(``prose`` section); all terms in ``rules/terms.yaml`` are allowed automatically.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.rule_files import aspell_prose_allowlist
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.aspell import misspelled

ALLOWLIST_FILE = "spelling_allowlist.yaml"
TECH_TERMS_FILE = "terms.yaml"

_NOT_PROSE = (
    re.compile(r"\A---.*?\n[ \t]*---[ \t]*$", re.DOTALL | re.MULTILINE),  # front matter
    re.compile(r"```.*?```", re.DOTALL),
    re.compile(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", re.DOTALL),
    re.compile(r"`[^`]+?`"),
    re.compile(r"\$\$.*?\$\$", re.DOTALL),
    re.compile(r"(?<!\$)\$(?!\$)[^$]+?\$(?!\$)"),
    re.compile(r"(?<=\])\([^)]+\)"),  # link target
    re.compile(r"\\(?:ref|index)\{[^}]*\}"),  # LaTeX refs and index entries
    re.compile(r"\[@[^\]]+\]|\{#[^}]+\}|@[a-z]+-[a-z0-9-]+"),  # citations and labels
    re.compile(r"https?://[^\s)>]+"),
    re.compile(r":::\s*\{[^}]+\}"),
    re.compile(r"\{\{<.*?>\}\}", re.DOTALL),
)
_HIDDEN = "\0"


def find(page: Page) -> Iterator[Finding]:
    """Report each stretch of prose that has a misspelled word."""
    passages = list(_passages(page.text))
    results = misspelled([_words(text) for _, text in passages], aspell_prose_allowlist())
    for (number, text), words in zip(passages, results):
        if words:
            yield Finding(
                number,
                "spelling-prose",
                f"Misspelled: {', '.join(words)}",
                context=text[:100] + ("..." if len(text) > 100 else ""),
                suggestion="Correct the spelling, or add a legitimate term to "
                f"books/config/binder/rules/{ALLOWLIST_FILE}.",
                severity="warning",
            )


def _passages(text: str) -> Iterator[tuple[int, str]]:
    """Yield the line number and text of each stretch of prose within a line.

    A line that starts with code, math, or markup is left out.
    """
    visible = list(text)
    for pattern in _NOT_PROSE:
        for match in pattern.finditer(text):
            visible[match.start() : match.end()] = re.sub(r"[^\n]", _HIDDEN, match[0])
    for number, line in enumerate("".join(visible).split("\n"), 1):
        if not line.startswith(_HIDDEN):
            for passage in line.split(_HIDDEN):
                if passage.strip():
                    yield number, passage.strip()


def _words(text: str) -> str:
    """Remove emphasis marks, and replace punctuation with spaces."""
    return re.sub(r"[^\w\s'-]", " ", re.sub(r"[#*_~]", "", text))


CHECK = Check(
    group="spelling",
    name="prose",
    report_name="spelling-prose",
    description="Spell check prose text (aspell)",
    find=find,
    needs="aspell",
    rule_file=(ALLOWLIST_FILE, TECH_TERMS_FILE),
    default=False,
)
