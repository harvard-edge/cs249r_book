"""Record that a person read a reference's source, for pages a program cannot read.

``bib reseal`` compares an entry with its source by itself, and is the first choice.
Some sources defeat it: a scanned report, a page that refuses programs, a DOI record
that leaves out an author. Someone then opens the page and quotes what it says. The
quotation, address, and date are kept, so that anyone can repeat the comparison.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional

from binder.cli.core import bib_parser
from binder.cli.core.bib_compare import clean_str
from binder.cli.core.project_config import resolve_bib_path

SOURCE = "confirmed_by_hand"
MIN_TITLE_WORDS = 0.5  # part of the title's words that the quotation must contain


def _words(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", clean_str(re.sub(r"\\[A-Za-z]+\s", "", text)))
    plain = "".join(c for c in plain if not unicodedata.combining(c)).lower()
    return re.findall(r"[^\W_]+", plain)


def _value(entry: bib_parser.Entry, name: str) -> str:
    found = entry.get(name)
    return found.value if found else ""


def fields_in_quotation(entry: bib_parser.Entry, quotation: str) -> list[str]:
    """Return which of title, author, year, and pages the quotation shows."""
    quoted = _words(quotation)
    shown = []
    title = _words(_value(entry, "title"))
    if title and sum(w in quoted for w in title) / len(title) >= MIN_TITLE_WORDS:
        shown.append("title")
    people = _value(entry, "author") or _value(entry, "editor")
    first = _words(re.split(r"\s+and\s+|,", people.strip())[0])
    if first and all(w in quoted for w in first):
        shown.append("author")
    for name in ("year", "pages"):
        numbers = _words(_value(entry, name))
        if numbers and all(n in quoted for n in numbers):
            shown.append(name)
    return shown


def confirm_entry(
    repo_root: Path, key: str, url: str, quotation: str, reason: str, dry_run: bool = False
) -> tuple[bool, str]:
    """Record an entry as confirmed by hand; refuse if the quotation lacks its title."""
    if not (url.startswith(("http://", "https://")) and quotation.strip() and reason.strip()):
        return False, "needs the page's address, the words it shows, and why a program could not check it"
    bib_path = resolve_bib_path("master", repo_root)
    manifest_path = resolve_bib_path("manifest", repo_root)
    if not bib_path.is_file() or not manifest_path.is_file():
        return False, f"{bib_path} or {manifest_path} not found"
    matches = [e for e in bib_parser.parse_bib(bib_path.read_text(encoding="utf-8"))[0] if e.key == key]
    if len(matches) != 1:
        return False, f"expected exactly one @{{{key}}} in {bib_path.name}, found {len(matches)}"
    entry = matches[0]
    shown = fields_in_quotation(entry, quotation)
    if "title" not in shown:
        return False, "the quotation does not contain the entry's title"

    message = f"confirmed @{{{key}}} by hand (the quotation shows: {', '.join(shown)})"
    if dry_run:
        return True, "would have " + message
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[key] = {
        "key": key,
        "file": bib_path.resolve().relative_to(repo_root.resolve()).as_posix(),
        "entry_type": entry.entry_type,
        "title": clean_str(_value(entry, "title")),
        "year": _value(entry, "year"),
        "entry_hash": bib_parser.compute_entry_hash(entry.raw),
        "status": "verified",
        "verified_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "details": {
            "source": SOURCE,
            "url": url,
            "quotation": re.sub(r"\s+", " ", quotation).strip(),
            "reason": reason.strip(),
            "checked_fields": shown,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True, message


def confirmed_by_hand(repo_root: Path, manifest_path: Optional[Path] = None) -> list[dict[str, Any]]:
    """Return every record that rests on a person's reading, in key order."""
    path = manifest_path or resolve_bib_path("manifest", repo_root)
    records = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return [r for _, r in sorted(records.items()) if (r.get("details") or {}).get("source") == SOURCE]
