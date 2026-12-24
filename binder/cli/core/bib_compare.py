"""Compare a bibliography entry with the record its publisher or archive gives.

The gateway fetches the record; this module only compares, and makes no requests.
"""

from __future__ import annotations

import html
import io
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from typing import Any

PDF_LIMIT = 60_000_000
_SEPARATOR = re.compile(r"(\s+[|·•–—-]\s+|\s*::\s*|\s*\|\s*)")


def clean_str(s: str) -> str:
    """Remove LaTeX braces and quotes, and write every dash and run of spaces one way."""
    s = re.sub(r"[{}\\'\"`‘’“”]", "", s)
    s = re.sub(r"\s*(?:-{2,}|[‐-―])\s*", "-", s)
    return re.sub(r"\s+", " ", s).strip()


def string_similarity(a: str, b: str) -> float:
    """Normalized string similarity between 0.0 and 1.0."""
    return SequenceMatcher(None, clean_str(a).lower(), clean_str(b).lower()).ratio()


def pdf_opening_text(data: bytes, pages: int = 3) -> str:
    """Return the text of a PDF's first pages, or ``""`` if it cannot be read."""
    try:
        from pypdf import PdfReader

        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages[:pages])
    except Exception as exc:  # pypdf raises many types on damaged files
        print(f"bib gateway: reading the PDF failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return ""


def declared_site_name(page: str) -> str:
    """Return the ``og:site_name`` a web page declares."""
    for tag in re.findall(r"<meta\b[^>]*>", page, re.I):
        if re.search(r"""property\s*=\s*["']og:site_name["']""", tag, re.I):
            content = re.search(r"""\bcontent\s*=\s*(["'])(.*?)\1""", tag, re.I)
            return html.unescape(content.group(2)).strip() if content else ""
    return ""


def titles_without_site_name(page_title: str, domain: str, site_name: str = "") -> list[str]:
    """Return a page title without the site's own name at its start or end.

    ``AI and compute | OpenAI`` on openai.com gives ``AI and compute``. A part is
    removed only if it is the declared site name or shares a word with the domain,
    so ``Attention | Part Two`` keeps both parts.
    """
    parts = _SEPARATOR.split(page_title)
    host = _squash(domain)

    def names_site(part: str) -> bool:
        words = [w for w in re.findall(r"[a-z0-9]+", part.lower()) if len(w) > 2 and w not in {"www", "com", "org"}]
        return bool(site_name and _squash(part) == _squash(site_name)) or any(w in host for w in words)

    found = []
    end = len(parts)
    while end > 2 and names_site(parts[end - 1]):
        end -= 2
        found.append("".join(parts[:end]))
    start = 0
    while start + 2 < len(parts) and names_site(parts[start]):
        start += 2
        found.append("".join(parts[start:]))
    return found


def compare_entry_to_source(entry: Any, resolved: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Check an edited bib entry's identity fields against freshly resolved source metadata.

    Returns ``(checked, mismatches)``. A field is checked only when the source
    reports it; the title must always be available. Authors must match the
    source's list in order by surname (diacritics and particles folded), and the
    year, DOI, and pages must match.

    Four differences are not mismatches (2026-12-24): a site's own name around the
    page title; a PDF that states no title but prints the entry's title and first
    author on its first pages; a record that gives only the first page; and an arXiv
    record up to three years older than the published version the entry cites.
    """
    evidence = resolved.get("evidence", {})
    fields = resolved.get("fields", {})
    checked: list[str] = []
    mismatches: list[str] = []

    def compare(name: str, problem: str | None) -> None:
        checked.append(name)
        if problem:
            mismatches.append(f"{name}: {problem}")

    if resolved.get("pdf_text"):
        compare("title", _pdf_problem(entry, resolved["pdf_text"]))
    else:
        source_title = evidence.get("canonical_title") or evidence.get("page_title") or fields.get("title", "")
        if source_title:
            compare("title", _title_problem(entry, source_title, resolved))
        else:
            mismatches.append("title: the source reported no title to check against")

    if evidence.get("canonical_authors"):
        ours = [surname_token(a) for a in re.split(r"\s+and\s+", entry_field(entry, "author")) if a.strip()]
        theirs = [surname_token(a) for a in evidence["canonical_authors"]]
        compare("author", f"surnames {ours} vs source {theirs}" if ours != theirs else None)

    if evidence.get("canonical_year"):
        compare("year", _year_problem(entry, evidence))

    source_doi = (evidence.get("doi") or fields.get("doi") or "").lower()
    doi = entry_field(entry, "doi").lower()
    if doi and source_doi:
        compare("doi", f"{doi} vs source {source_doi}" if doi != source_doi else None)
    elif doi:
        mismatches.append("doi: the entry carries a DOI the source did not report")

    source_pages = evidence.get("canonical_pages") or fields.get("pages") or ""
    pages = entry_field(entry, "pages")
    if source_pages and pages:
        ours, theirs = (re.sub(r"\s*[-–]+\s*", "-", p) for p in (pages, source_pages))
        first_page_only = "-" not in theirs and ours.split("-")[0] == theirs
        differ = ours != theirs and not first_page_only
        compare("pages", f"{pages} vs source {source_pages}" if differ else None)

    return checked, mismatches


def entry_field(entry: Any, name: str) -> str:
    """Return a field's value on one line, or ``""``."""
    field = entry.get(name)
    return re.sub(r"\s+", " ", field.value).strip() if field else ""


def surname_token(name: str) -> str:
    """Last token of an author's family name, casefolded and diacritics-folded."""
    # The bibliography writes accents as LaTeX escapes (M\k{a}dry, J\"{u}rgen,
    # {\i}); reduce each to its base letter before comparing with source names.
    name = re.sub(r"\\([a-zA-Z]{1,2})\s*\{\s*([a-zA-Z])\s*\}", r"\2", name)
    name = re.sub(r"\\[`'^\"~=.]\s*\{?\s*([a-zA-Z])\s*\}?", r"\1", name)
    name = re.sub(r"\\(ss|ae|oe|aa|o|l|i|j)\b", r"\1", name, flags=re.I)
    name = clean_str(name)
    family = name.split(",")[0] if "," in name else (name.split()[-1] if name.split() else "")
    tokens = [w for w in family.split() if w.lower().strip(".") not in {"jr", "sr", "ii", "iii", "iv"}]
    return _fold(tokens[-1] if tokens else "")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").casefold()


def _squash(text: str) -> str:
    """Letters and digits only, without case or accents."""
    return re.sub(r"[^a-z0-9]", "", _fold(clean_str(text)))


def _title_problem(entry: Any, source_title: str, resolved: dict[str, Any]) -> str | None:
    evidence = resolved.get("evidence", {})
    title = entry_field(entry, "title")
    source_title = re.sub(r"</?[a-zA-Z]+>", "", source_title)  # Crossref keeps <i> and <sub>
    candidates = [source_title]
    if evidence.get("canonical_subtitle"):
        candidates.append(f"{source_title}: {evidence['canonical_subtitle']}")
    if not evidence.get("canonical_title"):
        candidates += titles_without_site_name(
            source_title, evidence.get("domain", ""), resolved.get("site_name", "")
        )
    score = max(string_similarity(title, c) for c in candidates)
    return f"similarity {score:.2f} < 0.90 ({title!r} vs {source_title!r})" if score < 0.9 else None


def _pdf_problem(entry: Any, pdf_text: str) -> str | None:
    """A PDF's first pages must print the entry's whole title and its first author."""
    text = _squash(pdf_text)
    title = _squash(entry_field(entry, "title"))
    author = re.split(r"\s+and\s+", entry_field(entry, "author"))[0]
    name = _squash(author) if author.startswith("{") else surname_token(author)
    if len(title) >= 12 and title in text and name and name in text:
        return None
    return "the PDF's first pages do not print the entry's title and first author"


def _year_problem(entry: Any, evidence: dict[str, Any]) -> str | None:
    year, source_year = entry_field(entry, "year"), str(evidence["canonical_year"])
    if year == source_year:
        return None
    venue = " ".join(entry_field(entry, n) for n in ("journal", "booktitle", "howpublished", "note")).lower()
    published = bool(venue.strip()) and "arxiv" not in venue and "preprint" not in venue
    later_version = year.isdigit() and 0 < int(year) - int(source_year) <= 3
    if evidence.get("source") == "arxiv" and published and later_version:
        return None
    return f"{year} vs source {source_year}"
