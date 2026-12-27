"""The list of topics, and every check they contribute."""

from __future__ import annotations

from binder.topics import (
    bib,
    code,
    concepts,
    contracts,
    datasets,
    epub,
    figures,
    footnotes,
    index,
    markup,
    math,
    mlsysim,
    notation,
    pdf,
    prose,
    refs,
    selfcheck,
    structure,
    tables,
)
from binder.topics.check import Check

TOPICS = (
    bib,
    code,
    concepts,
    contracts,
    datasets,
    epub,
    figures,
    footnotes,
    index,
    markup,
    math,
    mlsysim,
    notation,
    pdf,
    prose,
    refs,
    selfcheck,
    structure,
    tables,
)

CHECKS: tuple[Check, ...] = tuple(check for topic in TOPICS for check in topic.CHECKS)


def checks_in_group(group: str) -> list[Check]:
    """Return the checks behind ``binder check <group>``, in the order they run."""
    return [check for check in CHECKS if check.group == group]
