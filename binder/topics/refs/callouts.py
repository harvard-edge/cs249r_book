"""Numbered callouts: their label prefixes, and the noun that prose puts before each number.

``\\ref{nbk-x}`` prints only a number, so prose writes "napkin math \\ref{nbk-x}".
"""

from __future__ import annotations

import re
from functools import lru_cache

from binder.cli.core.project_config import default_repo_root

BLOCKS_FILE = "custom-numbered-blocks.yml"
_PREFIX = re.compile(r"^\s*prefix:\s*([A-Za-z][A-Za-z0-9]*)", re.MULTILINE)

# "notebook" is retired. It is listed so that callout-ref-case can say so.
NOUNS = {
    "nbk": r"notebooks?|napkin[ -]math",
    "pri": r"principles?",
    "dfn": r"definitions?|invariants?",
    "exmp": r"examples?",
    "lhs": r"lighthouses?",
    "psp": r"(?:systems )?perspectives?",
    "thrm": r"theorems?",
    "chk": r"checkpoints?",
    "cs": r"case stud(?:y|ies)",
    "ws": r"war stor(?:y|ies)",
}


@lru_cache(maxsize=1)
def prefixes() -> tuple[str, ...]:
    """Return the label prefixes in the book's configuration, longest first."""
    path = default_repo_root() / "books/config/shared/base" / BLOCKS_FILE
    found = set(_PREFIX.findall(path.read_text(encoding="utf-8")))
    if not found:
        raise ValueError(f"no callout prefixes in {path}")
    return tuple(sorted(found, key=lambda prefix: (-len(prefix), prefix)))
