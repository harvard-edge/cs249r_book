"""The name and year in a key belong to the entry.

Bad: ``@article{smith2020, author = {Jones, Ann}}``. Good: ``@article{jones2020, ...}``.

Opt-in, because some keys are named after a project on purpose. ``key-year``
is the half that always runs.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterator

from binder.cli.core.bib_parser import Entry
from binder.cli.core.rule_files import rule_data
from binder.topics.bib.entries import entries, field, label
from binder.topics.bib.key_year import TERMS, name_and_year, year_mismatch
from binder.topics.check import Check, Finding, Page

_ACCENT = re.compile(r"\\(?:['\"`^~]\{?(\w)\}?|[a-zA-Z]\{(\w)\})")  # \'e, \'{e}, and \v{s}


def find(page: Page) -> Iterator[Finding]:
    """Report keys that name none of the entry's authors, or the wrong year."""
    for entry in entries(page):
        yield from _name_mismatch(entry)
        yield from year_mismatch(entry)


def _name_mismatch(entry: Entry) -> Iterator[Finding]:
    parts, names = name_and_year(entry), surnames(field(entry, "author"))
    if not parts or not names:
        return
    # ``hebert2018`` may shorten Hebert-Johnson, and ``smithasplos2018`` adds a venue.
    if any(name.startswith(parts[0]) or parts[0].startswith(name) for name in map(_plain, names)):
        return
    yield Finding(
        line=entry.start_line,
        code="bib_key_surname_mismatch",
        message=(
            f"{label(entry)} — the key names '{parts[0]}', who is not an author "
            f"(first author: '{names[0]}')."
        ),
        context=label(entry),
        suggestion=(
            "Look up the work. If the entry is right, rename the key and its citations; "
            "if the key is right, replace the entry."
        ),
        severity="warning",
    )


def surnames(authors: str) -> list[str]:
    """Return the surnames in an author field, or none if an organization wrote the work."""
    names = []
    plain = re.sub(r"[{}]", "", _ACCENT.sub(r"\1\2", authors))
    for author in re.split(r"\s+and\s+", plain.strip()):
        surname = author.split(",")[0].strip() if "," in author else author.split(" ")[-1]
        if surname:
            names.append(surname)
    organizations = set(rule_data(TERMS).get("corporate_author_tokens", ()))
    return [] if organizations & {_unaccented(name) for name in names[:2]} else names


def _unaccented(name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", name.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _plain(name: str) -> str:
    """Return a surname as a key writes it: lowercase letters only."""
    return re.sub(r"[^a-z]", "", _unaccented(name))


CHECK = Check(
    group="bib",
    name="key-content",
    report_name="bib-key-content",
    description="The name and year in a citekey match the entry",
    find=find,
    note="the key names an author and the year; keys named after a project are deliberate",
    suffix=".bib",
    rule_file=TERMS,
    default=False,
)
