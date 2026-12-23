"""Change words to the spellings in ``rules/mitpress_terms.yaml``.

Before: ``a tradeoff in pytorch``. After: ``a trade-off in PyTorch``.

This module turns text into text. ``binder format mitpress-terms`` writes the file.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterator, NamedTuple, Sequence

from binder.cli.core.rule_files import rule_data
from binder.topics.prose.markdown import blank, body_lines, replace_spans

TERMS_FILE = "mitpress_terms.yaml"

_NOT_PROSE = (
    re.compile(r"`[^`]*`"),
    re.compile(r"\$\$?[^$]*\$\$?"),
    re.compile(r"\]\([^)]*\)"),  # link and image targets
    re.compile(r"\{[^}]*\}"),
    re.compile(r"@[\w:.\-/]+"),
    re.compile(r"\[\^[^\]]*\]"),
    re.compile(r"\bfn-[\w-]+"),
)


class _Rules(NamedTuple):
    """The terms file, compiled."""

    spellings: tuple[tuple[re.Pattern[str], str], ...]  # wrong form, right form
    names: tuple[tuple[re.Pattern[str], str], ...]  # any case, right case
    exempt: tuple[re.Pattern[str], ...]  # phrases to leave alone


def fix_terms(text: str) -> str:
    """Return the text with every term in the book's spelling."""
    lines = text.splitlines(keepends=True)
    for index, line, edits in misspelled_terms([line.rstrip("\n") for line in lines]):
        lines[index] = replace_spans(line, edits) + lines[index][len(line) :]
    return "".join(lines)


def misspelled_terms(
    lines: Sequence[str],
) -> Iterator[tuple[int, str, list[tuple[int, int, str]]]]:
    """Yield ``(index, line, edits)`` for each line of prose with a term to change."""
    exempt = _rules().exempt
    for number, line in body_lines(lines):
        if not line.lstrip().startswith("#|"):
            edits = _edits(blank(line, *exempt, *_NOT_PROSE))
            if edits:
                yield number - 1, line, edits


def _edits(prose: str) -> list[tuple[int, int, str]]:
    """Return the ``(start, end, right form)`` changes for one line, without overlaps."""
    rules = _rules()
    found = [
        (*match.span(), match.expand(right))
        for wrong, right in rules.spellings
        for match in wrong.finditer(prose)
    ]
    found += [
        (*match.span(), name)
        for pattern, name in rules.names
        for match in pattern.finditer(prose)
        if match[0] != name
    ]
    edits: list[tuple[int, int, str]] = []
    for edit in sorted(found):
        if not edits or edit[0] >= edits[-1][1]:
            edits.append(edit)
    return edits


@lru_cache(maxsize=1)
def _rules() -> _Rules:
    """Compile the terms file."""
    data = rule_data(TERMS_FILE)
    return _Rules(
        spellings=tuple(
            (re.compile(item["pattern"]), item["replacement"])
            for item in data.get("spelling_terms") or []
        ),
        names=tuple(
            (re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE), name)
            for name in data.get("case_terms") or []
        ),
        exempt=tuple(re.compile(item["pattern"]) for item in data.get("exempt_patterns") or []),
    )
