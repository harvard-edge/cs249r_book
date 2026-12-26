"""What a BibTeX entry must contain, and how each field is written.

``hygiene`` reports the errors here and ``style`` reports the warnings and notes.
Publisher lists, journal expansions, preprints, and field schemas live in
``books/config/binder/rules/bib_terms.yaml``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterator

from binder.cli.core.bib_parser import (
    Entry,
    forbidden_fields,
    journal_abbrev_patterns,
    required_bib_fields,
)
from binder.cli.core.rule_files import rule_data
from binder.topics.bib.entries import field

_INITIALS = re.compile(r",\s+[A-Z]\.(?:\s+[A-Z]\.)*(?:\s+and\b|$|\s*,)")
_DEFAULT_SMALL_WORDS = (
    "The", "And", "Or", "For", "Of", "In", "On", "At", "To", "As", "By", "From",
    "Into", "Over", "With", "About", "An", "But", "Nor", "So", "Yet", "Vs", "Vs.", "Via",
)


def _canonical_publishers() -> frozenset[str]:
    raw = rule_data("bib_terms.yaml").get("canonical_publishers")
    return frozenset(str(x) for x in raw) if isinstance(raw, list) and raw else frozenset()


def __getattr__(name: str):
    if name == "REQUIRED_FIELDS":
        return required_bib_fields()
    if name == "CANONICAL_PUBLISHERS":
        return set(_canonical_publishers())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _preprint_pattern() -> re.Pattern[str]:
    raw = rule_data("bib_terms.yaml").get("preprint_servers")
    servers = [re.escape(str(x)) for x in raw] if isinstance(raw, list) and raw else ["arxiv", "biorxiv", "medrxiv", "ssrn"]
    return re.compile("|".join(servers), re.IGNORECASE)


def _volumeless_journals() -> tuple[str, ...]:
    raw = rule_data("bib_terms.yaml").get("volumeless_journals")
    return tuple(str(x) for x in raw) if isinstance(raw, list) and raw else ("Transactions on Machine Learning Research",)


def _capital_small_word_pattern() -> re.Pattern[str]:
    raw = rule_data("bib_terms.yaml").get("title_small_words")
    words = [re.escape(str(x)) for x in raw] if isinstance(raw, list) and raw else [re.escape(w) for w in _DEFAULT_SMALL_WORDS]
    words_sorted = sorted(words, key=len, reverse=True)
    return re.compile(r"(?<=[a-z0-9)\]'\"}])\s+(?:" + "|".join(words_sorted) + r")(?![A-Za-z])")


@dataclass(frozen=True)
class Violation:
    """One broken rule. ``severity`` is ``error``, ``warning``, or ``info``."""

    entry_key: str
    entry_line: int
    severity: str
    rule: str
    message: str


def validate_entry(entry: Entry) -> list[Violation]:
    """Return every rule an entry breaks."""
    rules = (_required, _fields, _journal, _publisher, _author, _pages, _doi, _title, _booktitle)
    return [
        Violation(entry.key, entry.start_line, severity, rule, message)
        for find in rules
        for severity, rule, message in find(entry)
    ]


_Found = Iterator[tuple[str, str, str]]


def _required(entry: Entry) -> _Found:
    for name in required_bib_fields().get(entry.entry_type, ()):
        if not entry.has(name) and not (name == "year" and entry.has("date")):
            yield (
                "error",
                "missing-required-field",
                f"@{entry.entry_type} missing required field `{name}`",
            )


def _fields(entry: Entry) -> _Found:
    bad_fields = forbidden_fields()
    for item in entry.fields:
        if item.name.lower() in bad_fields:
            yield (
                "warning",
                "forbidden-field",
                f"field `{item.name}` is not used in this bibliography; remove it, "
                "or move an organization to `publisher`",
            )
        fragile = dict.fromkeys(char for char in item.value if _is_fragile(char))
        if fragile:
            points = ", ".join(f"U+{ord(char):04X}" for char in fragile)
            yield (
                "error",
                "unsupported-field-glyph",
                f"field `{item.name}` contains {points}, which can break the PDF build; "
                "remove it or use plain text",
            )


def _is_fragile(char: str) -> bool:
    """Return True for control characters and emoji. Accented letters are fine."""
    category = unicodedata.category(char)
    control = category.startswith("C") and char not in "\n\r\t"
    return control or (ord(char) >= 0x1F000 and category == "So")


def _journal(entry: Entry) -> _Found:
    journal = field(entry, "journal")
    for pattern, full_name in journal_abbrev_patterns():
        if re.search(pattern, journal):
            yield (
                "warning",
                "journal-abbreviated",
                f"journal `{journal}` looks abbreviated; write `{full_name}`",
            )
    if (
        entry.entry_type == "article"
        and journal
        and not entry.has("volume")
        and not _preprint_pattern().search(journal)
        and not any(vj in journal for vj in _volumeless_journals())
    ):
        yield (
            "warning",
            "article-missing-volume",
            "@article has no `volume`; only preprints may leave it out",
        )


def _publisher(entry: Entry) -> _Found:
    publisher = entry.get("publisher")
    known = _canonical_publishers()
    if publisher and known and publisher.value not in known:
        yield (
            "info",
            "publisher-not-canonical",
            f"publisher `{publisher.value}` is not in the list of known publishers",
        )


def _author(entry: Entry) -> _Found:
    if not entry.has("author"):
        return
    authors = field(entry, "author")
    if any(not name.strip().strip("{}").strip() for name in split_names(authors)):
        yield (
            "error",
            "author-empty-name-segment",
            "author list has an empty name between two `and`s; biber may skip the entry",
        )
    if re.search(r"\bet al\b", authors, re.IGNORECASE):
        yield "error", "author-et-al", "author list contains `et al.`; name every author"
    if "---" in authors or "—" in authors:
        yield (
            "error",
            "author-em-dash",
            "author list uses a dash for a repeated author; name every author",
        )
    if _INITIALS.search(authors):
        yield (
            "warning",
            "author-initials-only",
            "author list has initials for first names; write the names if they are published",
        )


def split_names(authors: str) -> list[str]:
    """Split an author list at each ``and`` that is outside braces."""
    names, depth, start = [], 0, 0
    for match in re.finditer(r"[{}]| and ", authors, re.IGNORECASE):
        if match[0] == "{":
            depth += 1
        elif match[0] == "}":
            depth = max(depth - 1, 0)
        elif depth == 0:
            names.append(authors[start : match.start()])
            start = match.end()
    return [*names, authors[start:]]


def _pages(entry: Entry) -> _Found:
    pages = field(entry, "pages")
    if "-" in pages and "--" not in pages:
        yield "warning", "pages-single-hyphen", f"pages `{pages}` needs `--` between the numbers"
    if re.match(r"pp?\.", pages, re.IGNORECASE):
        yield "warning", "pages-has-prefix", "pages is only the numbers, without `p.` or `pp.`"


def _doi(entry: Entry) -> _Found:
    doi = field(entry, "doi")
    if doi.startswith(("http://", "https://")):
        yield "warning", "doi-with-prefix", f"doi `{doi}` is a URL; write only the DOI"


def _title(entry: Entry) -> _Found:
    title = field(entry, "title")
    if title.endswith(".") and not title.endswith("..."):
        yield "warning", "title-trailing-period", "title ends with a period"
    if _is_all_caps(title, minimum=18):
        yield (
            "warning",
            "title-appears-all-caps",
            "title is in capitals; use sentence case, with braces around acronyms",
        )
    if _capital_small_word_pattern().search(title):
        yield (
            "info",
            "title-suspect-titlecase-function",
            "title capitalizes a word such as And or The; use sentence case unless it is a name",
        )


def _booktitle(entry: Entry) -> _Found:
    if entry.entry_type not in ("inproceedings", "incollection"):
        return
    booktitle = field(entry, "booktitle")
    if _is_all_caps(booktitle, minimum=14):
        yield (
            "warning",
            "booktitle-appears-all-caps",
            "booktitle is in capitals; write the full name of the proceedings",
        )
    words = re.sub(r"[{},]", " ", booktitle).split()
    if (
        len(booktitle) >= 6
        and "(" not in booktitle
        and len(words) <= 3
        and all(re.fullmatch(r"[A-Za-z-]{2,}", word) for word in words)
    ):
        yield (
            "info",
            "booktitle-suspect-acronym-only",
            "booktitle is very short; write the full name, then the acronym in parentheses",
        )


def _is_all_caps(text: str, *, minimum: int) -> bool:
    """Return True for text with at least ``minimum`` letters, all capitals, and no math."""
    letters = [char for char in text if char.isupper() or char.islower()]
    return len(letters) >= minimum and "$" not in text and all(c.isupper() for c in letters)
