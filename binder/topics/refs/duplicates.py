"""A label is defined once.

Bad: two figures labeled ``{#fig-scaling}``, so that ``@fig-scaling`` could mean either.

By default the check reads figures, tables, listings, and equations. Flags such as
``--sections`` or ``--all-types`` choose other kinds.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Collection, Iterator, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.refs.labels import definitions, kind, with_options

DEFAULT_KINDS = ("Figure", "Table", "Listing", "Equation")


def find_across(
    pages: Sequence[Page], kinds: Collection[str] = DEFAULT_KINDS
) -> Iterator[tuple[Page, Finding]]:
    """Report every place that defines a label with more than one definition."""
    places: dict[str, list[tuple[Page, int]]] = defaultdict(list)
    for page in pages:
        for number, label in definitions(page):
            if kind(label) in kinds:
                places[label].append((page, number))
    for label, defined_at in places.items():
        if len(defined_at) > 1:
            for page, number in defined_at:
                message = f"Duplicate {kind(label).lower()} label: {label}"
                yield page, Finding(number, "duplicate_label", message, label)


CHECK = Check(
    group="labels",
    name="duplicates",
    report_name="duplicate-labels",
    description="Detect duplicate label definitions",
    find_across=find_across,
    note="each label is defined once",
    with_options=lambda options: with_options(CHECK, options),
)
