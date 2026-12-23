"""The labels that a page defines, such as ``{#fig-scaling}``."""

from __future__ import annotations

import re
from dataclasses import replace
from functools import partial
from typing import Any, Collection, Iterator, Mapping

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Page

# The word for each kind of label. The book writes algorithms as ``algo-``, because
# Quarto's own ``alg-`` breaks the build.
KINDS = {
    "fig": "Figure",
    "tbl": "Table",
    "sec": "Section",
    "eq": "Equation",
    "lst": "Listing",
    "algo": "Algorithm",
    "alg": "Algorithm",
}
_PREFIX = "|".join(KINDS)
DEFINITION = re.compile(rf"\{{#((?:{_PREFIX})-[\w-]+)")
REFERENCE = re.compile(rf"@((?:{_PREFIX}|{_PREFIX.title()})-[\w-]+)")


def kind(label: str) -> str:
    """Return the word for a label's kind: ``Figure`` for ``fig-scaling``."""
    return KINDS[label.split("-", 1)[0]]


def definitions(page: Page) -> Iterator[tuple[int, str]]:
    """Yield the line and name of each label that the page defines outside code."""
    for number, line in lines_outside_code(page.lines):
        for label in DEFINITION.findall(line):
            yield number, label


def limited_to(check: Check, kinds: Collection[str]) -> Check:
    """Return a copy of a label check that reads only some kinds, such as ``Figure``."""
    return replace(check, find_across=partial(check.find_across, kinds=kinds))


def with_options(check: Check, options: Mapping[str, Any]) -> Check:
    """Return the check for the kinds asked for with ``--figures``, ``--all-types``, and so on."""
    every = options.get("all_types")
    kinds = [kind for kind in KINDS.values() if every or options.get(f"{kind.lower()}s")]
    return limited_to(check, kinds) if kinds else check
