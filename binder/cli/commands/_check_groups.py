"""The groups of ``binder check`` and the scopes in each."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from binder.topics.check import Check
from binder.topics.registry import checks_in_group


@dataclass(frozen=True)
class Scope:
    """One check of a group, as ``binder check <group> --scope <name>`` runs it.

    ``default`` says whether it also runs with its group, and so in the commit hook. A check
    that is slow, or that the book does not pass yet, has ``default=False``.
    """

    name: str
    default: bool = True
    note: str = ""
    check: Optional[Check] = None  # None only for ``references``, which asks online databases


Groups = Dict[str, List[Scope]]

# In the order that ``check all`` runs them.
DESCRIPTIONS = {
    "cli": "Public Binder command contract (help, reset, removed aliases)",
    "refs": "References, citations, inline Python, self-ref",
    "labels": "Duplicate labels, orphans, fig-label underscores",
    "headers": "Section header IDs ({#sec-...}), H1-H5 case policy (MIT Press §10.3.1)",
    "bib": "Bibliography hygiene — schema + canonical forms (§5)",
    "footnotes": "Placement, integrity, cross-chapter duplicates, sentence-case first letter",
    "figures": "Captions, float flow, image files",
    "markup": "Low-level markup (patterns, div-fences, dropcaps)",
    "prose": "Prose style (contractions, dup words, ASCII, above/below, Acknowledgments)",
    "punctuation": "Em-dash, slash, vs. period, e.g./i.e. comma, en-dash ranges",
    "numbers": "Units + percent spacing, binary units, percent-in-captions, currency",
    "math": "\\times spacing, attr-leaks, fmt/suffix discipline (LEGO), multiplier prose, optional render audit",
    "structure": "Heading levels, H2 landings, parts, Purpose-unnumbered",
    "code": "Python code blocks (echo: false, _str/_math export hygiene)",
    "tables": "Grid tables → pipe, table content hygiene, caption-required",
    "listings": "Code listings carry lst-cap when labeled",
    "index": "Index placement (\\index{} outside headings/callouts)",
    "images": "Image file formats, external URLs",
    "json": "JSON file syntax validation",
    "units": "Physics engine unit conversion tests",
    "notation": "Iron-law symbol consistency, registry, coverage, macros, collisions",
    "spelling": "Prose and TikZ spell checking (requires aspell)",
    "epub": "EPUB hygiene (source), smoke (built reader compat), epubcheck (built)",
    "pdf": "Built PDF cross-ref / LaTeX undefined-ref / traceback scan",
    "registry": "Constants → registry migration gates (sources, tests, appendix)",
    "sources": "Source notes in captions, and the sources of war stories",
    "references": "Bibliography vs academic DBs (hallucinator)",
    "content": "Content tree (shared/, frontmatter/ required)",
}


def _scopes(group: str) -> List[Scope]:
    """Return a scope for each check that ``binder/topics`` files under *group*."""
    if group == "references":  # slow, so it runs only on request
        note = "every entry is in an online database"
        return [Scope("hallucinator", default=False, note=note)]
    return [
        Scope(check.name, default=check.default, note=check.note, check=check)
        for check in checks_in_group(group)
    ]


GROUPS: Groups = {group: _scopes(group) for group in DESCRIPTIONS}
