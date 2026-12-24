"""What a BibTeX entry must contain, and how each field is written.

``hygiene`` reports the errors here and ``style`` reports the warnings and notes.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterator

from binder.cli.core.bib_parser import FORBIDDEN_FIELDS, JOURNAL_ABBREV_PATTERNS, Entry
from binder.topics.bib.entries import field

REQUIRED_FIELDS = {
    "inproceedings": ("author", "title", "booktitle", "publisher", "year"),
    "article": ("author", "title", "journal", "year"),
    "book": ("title", "publisher", "year"),
    "incollection": ("author", "title", "booktitle", "publisher", "year"),
    "techreport": ("author", "title", "institution", "year"),
    "phdthesis": ("author", "title", "school", "year"),
    "mastersthesis": ("author", "title", "school", "year"),
    "misc": ("title",),
}

# A publisher outside this list is a note: it may be right, but someone should look.
CANONICAL_PUBLISHERS = {
    "IEEE",
    "ACM",
    "ACM/IEEE",
    "PMLR",
    "OpenReview.net",
    "Curran Associates Inc.",
    "Curran Associates, Inc.",
    "Curran Associates",
    "Neural Information Processing Systems Foundation",
    "Neural Information Processing Systems Foundation, Inc.",
    "Neural Information Processing Systems Foundation, Inc. (NeurIPS)",
    "Association for Computational Linguistics",
    "USENIX Association",
    "USENIX",
    "Association for Computing Machinery",
    "Association for Computing Machinery (ACM)",
    "mlsys.org",
    "CIDR",
    "AAAI Press",
    "Springer",
    "Elsevier",
    "Nature Publishing Group",
    "AAAS",
    "arXiv",
    "Schloss Dagstuhl",
    "American Association for the Advancement of Science (AAAS)",
    "MIT Press",
    "The MIT Press",
    "Cambridge University Press",
    "Oxford University Press",
    "Harvard University Press",
    "Princeton University Press",
    "Morgan Kaufmann",
    "Morgan Kaufmann Publishers",
    "Morgan & Claypool",
    "Morgan & Claypool Publishers",
    "Wiley",
    "John Wiley & Sons",
    "Wiley-IEEE Press",
    "Wiley-Interscience",
    "O'Reilly Media",
    "Addison-Wesley",
    "Addison-Wesley Press",
    "Manning",
    "Manning Publications",
    "Academic Press",
    "Chapman & Hall",
    "Chapman & Hall/CRC",
    "Chapman and Hall/CRC",
    "CRC Press",
    "No Starch Press",
    "Apress",
    "Basic Books",
    "Pragmatic Bookshelf",
    "University of Chicago Press",
    "Public Library of Science",
    "PLOS",
    "PLOS ONE",
    "Robotics: Science and Systems Foundation",
    "VLDB Endowment",
    "SIAM",
    "Society for Industrial and Applied Mathematics (SIAM)",
    "Society for Industrial & Applied Mathematics (SIAM)",
    "Viking Penguin",
    "Science Research Council",
    "Dartmouth College",
    "Microsoft Research",
    "Carnegie Mellon University",
    "University of Toronto",
    "Stanford University",
    "Google Research",
    "Uber Engineering Blog",
    "VentureBeat",
    "IEEE Computer Society",
    "ISCA",
    "Sage Publications",
    "SAGE Publications",
    "Routledge",
    "Frontiers Media S.A.",
    "American Statistical Association",
    "Pearson",
    "Prentice Hall",
    "Internet Society",
    "Farrar, Straus and Giroux",
    "NATO Science Committee",
    # 2026-10-13: Nissenbaum, Privacy in Context (DOI 10.1515/9780804772891),
    # cited by Vol IV's responsibility chapter, is a Stanford University Press book.
    "Stanford University Press",
    # 2026-09-29: RSS proceedings (DOI prefix 10.15607) are published by the
    # RSS Foundation per Crossref; Vol IV cites them heavily.
    "Robotics: Science and Systems Foundation",
    # 2026-12-24: publishers of record for works cited in the 2027 release.
    "American Geophysical Union",
    "BMVA Press",
    "CSREA Press",
    "IBM",
    "Institute for Operations Research and the Management Sciences (INFORMS)",
    "Institute of Mathematical Statistics",
    "Mary Ann Liebert",
    "Omnipress",
    "Harvard Law School",
    "Pew Research Center",
    "Thinking Machines Lab",
    "Vercel",
}

_PREPRINT = re.compile(r"arxiv|biorxiv|medrxiv|ssrn", re.IGNORECASE)
_INITIALS = re.compile(r",\s+[A-Z]\.(?:\s+[A-Z]\.)*(?:\s+and\b|$|\s*,)")
_CAPITAL_SMALL_WORD = re.compile(
    r"(?<=[a-z0-9)\]'\"}])\s+(?:The|And|Or|For|Of|In|On|At|To|As|By|From|Into|Over|With|"
    r"About|An|But|Nor|So|Yet|Vs\.?|Via)\b"
)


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


_Found = Iterator[tuple[str, str, str]]  # severity, rule, message


def _required(entry: Entry) -> _Found:
    for name in REQUIRED_FIELDS.get(entry.entry_type, ()):
        # BibLaTeX writes the year as a full ``date``.
        if not entry.has(name) and not (name == "year" and entry.has("date")):
            yield (
                "error",
                "missing-required-field",
                f"@{entry.entry_type} missing required field `{name}`",
            )


def _fields(entry: Entry) -> _Found:
    for item in entry.fields:
        if item.name.lower() in FORBIDDEN_FIELDS:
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
    for pattern, full_name in JOURNAL_ABBREV_PATTERNS:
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
        and not _PREPRINT.search(journal)
        and "Transactions on Machine Learning Research" not in journal  # has no volumes
    ):
        yield (
            "warning",
            "article-missing-volume",
            "@article has no `volume`; only preprints may leave it out",
        )


def _publisher(entry: Entry) -> _Found:
    publisher = entry.get("publisher")
    if publisher and publisher.value not in CANONICAL_PUBLISHERS:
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
    if _CAPITAL_SMALL_WORD.search(title):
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
