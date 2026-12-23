"""The year in a key is the year of the entry.

Bad: ``@article{smith2015, year = {2020}}``: the key may belong to a different paper.
One year of difference is fine, because a preprint often appears the year before.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional

from binder.cli.core.bib_parser import Entry
from binder.cli.core.rule_files import rule_data
from binder.topics.bib.entries import entries, field, label
from binder.topics.check import Check, Finding, Page

TERMS = "bib_terms.yaml"
_NAME_AND_YEAR = re.compile(r"([a-z]+)(\d{4})")


def name_and_year(entry: Entry) -> Optional[tuple[str, str]]:
    """Return ``("smith", "2020")`` for ``smith2020deep``, or None for other keys.

    ``iso26262`` is a standard's number, not a name and a year.
    """
    match = _NAME_AND_YEAR.match(entry.key.lower())
    if not match or match[1] in rule_data(TERMS).get("standards_key_prefixes", ()):
        return None
    return match[1], match[2]


def find(page: Page) -> Iterator[Finding]:
    """Report entries whose year is more than one away from the year in the key."""
    for entry in entries(page):
        yield from year_mismatch(entry)


def year_mismatch(entry: Entry) -> Iterator[Finding]:
    """Report one entry if its key and its ``year`` field disagree."""
    parts, year = name_and_year(entry), field(entry, "year")
    if not parts or not year:
        return
    key_year = parts[1]
    if year.isdecimal() and abs(int(year) - int(key_year)) <= 1:
        return
    yield Finding(
        line=entry.start_line,
        code="bib_key_year_mismatch",
        message=(
            f"{label(entry)} — the key says {key_year} but the year field says {year}. "
            "The entry may describe a different work."
        ),
        context=label(entry),
        suggestion=(
            f"Look up the work. If {year} is right, rename the key and its citations; "
            f"if {key_year} is right, correct the year field."
        ),
    )


CHECK = Check(
    group="bib",
    name="key-year",
    report_name="bib-key-year",
    description="The year in a citekey matches the entry's year",
    find=find,
    note="the year in the key is the year of the entry, give or take one",
    suffix=".bib",
    rule_file=TERMS,
)
