"""Find the citations in a chapter, for every check and command that reads them."""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.project_config import resolve_volume_names

BIBLIOGRAPHY = "references.bib"  # in books/, shared by all volumes
BOOK_FOLDERS = set(resolve_volume_names()) | {"frontmatter", "backmatter"}
_ENTRY = re.compile(r"^@\w+\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)

# A bibliography citation begins at a token boundary. The negative lookbehind
# prevents MakeIndex sort/display separators such as
# ``\index{DAM Taxonomy@D·A·M Taxonomy}`` from being read as bare citations.
CITATION_REF_PATTERN = re.compile(r"(?<![A-Za-z0-9])@([A-Za-z0-9_:\-.]+)")
CITATION_BRACKET_PATTERN = re.compile(r"\[-?@[A-Za-z0-9_:\-.]+(?:;\s*-?@[A-Za-z0-9_:\-.]+)*\]")

EXCLUDED_CITATION_PREFIXES = (
    "fig-", "tbl-", "sec-", "eq-", "lst-", "alg-", "algo-", "ch-", "nb-",
    "Fig-", "Tbl-", "Sec-", "Eq-", "Lst-", "Alg-", "Algo-",
)
# Lowercase non-citation cross-reference prefixes (Quarto core + theorem/exercise families).
NON_CITATION_PREFIXES = (
    tuple(dict.fromkeys(p.lower() for p in EXCLUDED_CITATION_PREFIXES))
    + ("exr-", "exm-", "thm-", "cor-", "cnj-", "def-", "prp-", "rem-", "prf-")
)

_NOT_PROSE = re.compile(  # where "@" does not cite: YAML, comments, CSS, code, "pass@k" in math
    r"\A---\n.*?\n---$"
    r"|<!--.*?-->"
    r"|<(?P<tag>style|script)\b.*?</(?P=tag)>"
    r"|^[ \t]*(?P<fence>```|~~~).*?^[ \t]*(?P=fence)[^\n]*$"
    r"|`[^`\n]*`"
    r"|\$\$.*?\$\$"
    r"|(?<!\\)\$[^$\n]+\$",
    re.DOTALL | re.MULTILINE | re.IGNORECASE,
)
_CITATION = re.compile(r"(?<![\w=])@([A-Za-z][\w:.-]*)")
_INITIALS = re.compile(r"[A-Z](\.[A-Z])*")


def citations(text: str) -> Iterator[tuple[int, str]]:
    """Yield (line number, key) for each citation in the prose of a chapter."""
    prose = _NOT_PROSE.sub(lambda hidden: "\n" * hidden[0].count("\n"), text)
    for number, line in enumerate(prose.split("\n"), 1):
        for match in _CITATION.finditer(line):
            key = match[1].rstrip(".:")
            if not key.lower().startswith(NON_CITATION_PREFIXES) and not _INITIALS.fullmatch(key):
                yield number, key


def in_the_book(path: str) -> bool:
    """Return True for a page of a volume, not one shared with the website."""
    folders = set(resolve_volume_names()) | {"frontmatter", "backmatter"}
    return bool(folders & set(path.split("/")))


def bibliography_keys(text: str) -> set[str]:
    """Return the key of every entry in the text of a ``.bib`` file."""
    return set(_ENTRY.findall(text))
