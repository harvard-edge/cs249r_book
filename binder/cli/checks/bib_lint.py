#!/usr/bin/env python3
"""BibTeX linter, validator, and formatter for the MLSysBook project.

Enforces the canonical schema and formatting rules documented in
the project prose style guide §5 Bibliography Hygiene.

Usage:
    python3 binder/tools/bib_lint.py <file.bib> [--check|--fix|--report]
    python3 binder/tools/bib_lint.py --all [--check|--fix|--report]
    ./binder/binder check bib

Modes:
    --check   Exit 1 if any violations found; no output rewrites.
              Default when called from pre-commit.
    --fix     Rewrite the file(s) to canonical form: fix field order,
              indentation, quoting, spacing, trailing commas.
    --report  Print a detailed violation report without rewriting.
              Default when called directly.

What it does:
    1. Parses .bib files with a proper state machine (brace counting +
       quote tracking). Handles nested braces in titles correctly.
    2. Validates each entry against §5 schema: required fields per
       entry type, author list rules, journal spell-out, publisher
       canonical forms, title trailing period / all-caps paste, title
       Title-Case heuristics, short `booktitle` without `(ACRONYM)`,
       @article + volume (non-preprint), pages `p.`/`pp.` prefix, etc.
    3. Auto-fixes safely-fixable violations: field reordering,
       indentation, quote style, trailing commas, en-dash in pages.
    4. Reports unfixable violations (missing required fields,
       abbreviated journal names, initial-only authors) as warnings
       so the Pass 16+ sweep can address them through source verification.

What it does NOT do:
    - Invent missing field values. If `publisher` is absent, it is
      reported, not filled.
    - Verify metadata against external sources. That's the job of the
      batch review sweep + (future) Crossref refresh tool.
    - Rewrite or paraphrase content. All field VALUES are preserved
      byte-exact across --fix runs; only FORMATTING changes.

Integration points:
    - Binder: imported by `./binder/binder check bib`, which owns the
      publication gate and emits structured JSON.
    - Compatibility CLI: `binder/tools/bib_lint.py` is a thin wrapper for
      ad-hoc reports, formatting, and baseline regeneration.
    - Apply pipeline: the batch review sweep calls `apply_fields()` on
      each .bib file after verified metadata is returned. This
      function is the SAFE way to insert new fields into an entry —
      no regex, no brace-counting bugs.

Canonical rule source:
    the project prose style guide §5 "Bibliography Hygiene" (see also
    `book-prose-merged.md` if present).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# ─── Allow-list for pre-existing issues ──────────────────────────────────────

# Location of the baseline files that grandfather known pre-existing
# violations. The pre-commit hook checks new violations against this
# baseline -- violations in the baseline are allowed; anything else
# blocks the commit. The baseline is regenerated via --baseline /
# --style-baseline mode and committed to the repo so it's auditable.
BOOK_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BOOK_DIR.parent
ALLOW_LIST_PATH = BOOK_DIR / "tools" / "bib_lint_baseline.json"
STYLE_ALLOW_LIST_PATH = BOOK_DIR / "tools" / "bib_lint_style_baseline.json"
STYLE_BASELINE_SEVERITIES = {"warning", "info"}


def baseline_file_key(path: str | Path, repo_root: Path | None = None) -> str:
    """Return the stable repo-relative path stored in bib lint baselines."""
    p = Path(path)
    root = (repo_root or REPO_ROOT).resolve()
    if p.is_absolute():
        try:
            return p.resolve().relative_to(root).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix()


def load_baseline() -> set[tuple[str, str, str]]:
    """Load the baseline allow-list as a set of (file, key, rule) tuples."""
    if not ALLOW_LIST_PATH.exists():
        return set()
    data = json.loads(ALLOW_LIST_PATH.read_text())
    base = set()
    for e in data.get("allowed", []):
        f = e["file"]
        base.add((f, e["key"], e["rule"]))
        if f == "books/references.bib":
            base.add(("bibs/references.bib", e["key"], e["rule"]))
        elif f == "bibs/references.bib":
            base.add(("books/references.bib", e["key"], e["rule"]))
    return base


def load_style_baseline() -> set[tuple[str, str, str]]:
    """Load the warning/info allow-list as (file, key, rule) tuples."""
    if not STYLE_ALLOW_LIST_PATH.exists():
        return set()
    data = json.loads(STYLE_ALLOW_LIST_PATH.read_text())
    base = set()
    for e in data.get("allowed", []):
        f = e["file"]
        base.add((f, e["key"], e["rule"]))
        if f == "books/references.bib":
            base.add(("bibs/references.bib", e["key"], e["rule"]))
        elif f == "bibs/references.bib":
            base.add(("books/references.bib", e["key"], e["rule"]))
    return base


def save_baseline(violations: list[tuple[str, "Violation"]]) -> None:
    """Write the baseline allow-list from a list of (file, violation) pairs."""
    entries = sorted(
        [
            {"file": fp, "key": v.entry_key, "rule": v.rule,
             "message": v.message}
            for fp, v in violations
            if v.severity == "error"
        ],
        key=lambda e: (e["file"], e["key"], e["rule"]),
    )
    ALLOW_LIST_PATH.write_text(
        json.dumps(
            {
                "description": (
                    "bib_lint allow-list: pre-existing violations grandfathered "
                    "at the time of the baseline. New violations NOT in this file "
                    "will block commits. Regenerate via: "
                    "python3 binder/tools/bib_lint.py --all --baseline"
                ),
                "generated": "2026-04-08",
                "allowed": entries,
            },
            indent=2,
        )
        + "\n"
    )


def save_style_baseline(violations: list[tuple[str, "Violation"]]) -> None:
    """Write the baseline allow-list for known warning/info metadata debt."""
    entries = sorted(
        [
            {
                "file": fp,
                "key": v.entry_key,
                "rule": v.rule,
                "severity": v.severity,
                "message": v.message,
            }
            for fp, v in violations
            if v.severity in STYLE_BASELINE_SEVERITIES
        ],
        key=lambda e: (e["file"], e["key"], e["rule"]),
    )
    STYLE_ALLOW_LIST_PATH.write_text(
        json.dumps(
            {
                "description": (
                    "bib_lint style allow-list: pre-existing warning/info "
                    "metadata debt grandfathered when the Binder bib style "
                    "ratchet was enabled. New warning/info issues NOT in this "
                    "file will block `./binder/binder check bib` with actionable "
                    "suggestions. Regenerate only after reviewing or accepting "
                    "current debt via: python3 binder/tools/bib_lint.py --all "
                    "--style-baseline"
                ),
                "generated": "2026-06-14",
                "allowed": entries,
            },
            indent=2,
        )
        + "\n"
    )


# ─── Canonical schema (from §5) ──────────────────────────────────────────────

REQUIRED_FIELDS: dict[str, list[str]] = {
    "inproceedings": ["author", "title", "booktitle", "publisher", "year"],
    "article": ["author", "title", "journal", "year"],
    "book": ["title", "publisher", "year"],  # author OR editor
    "incollection": ["author", "title", "booktitle", "publisher", "year"],
    "techreport": ["author", "title", "institution", "year"],
    "phdthesis": ["author", "title", "school", "year"],
    "mastersthesis": ["author", "title", "school", "year"],
    "misc": ["title"],
}

# Canonical field order per entry type (from §5 template)
CANONICAL_ORDER: dict[str, list[str]] = {
    "inproceedings": [
        "author", "editor", "title", "booktitle", "publisher",
        "year", "pages", "volume", "series", "address", "doi", "url",
    ],
    "article": [
        "author", "title", "journal", "volume", "number", "pages",
        "year", "month", "doi", "url",
    ],
    "book": [
        "author", "editor", "title", "publisher", "year", "edition",
        "address", "isbn", "doi", "url",
    ],
    "incollection": [
        "author", "title", "booktitle", "editor", "publisher",
        "year", "pages", "doi", "url",
    ],
    "techreport": [
        "author", "title", "institution", "year", "number", "type",
        "url", "doi",
    ],
    "phdthesis": [
        "author", "title", "school", "year", "type", "url", "doi",
    ],
    "mastersthesis": [
        "author", "title", "school", "year", "type", "url", "doi",
    ],
    "misc": [
        "author", "title", "year", "howpublished", "publisher",
        "institution", "note", "url", "doi",
    ],
}

# Fields forbidden by §5 (MIT Press round 1 cleanup)
FORBIDDEN_FIELDS: set[str] = {
    "address",       # publisher locations removed in round 1
    "organization",  # replaced with publisher per §5
    "x-no-doi",  # removed with old audit-stamp workflow
    "x-verified",
    "x-verified-by",
    "x-verified-source",
    "x-verified-status",
}

# Common abbreviated-journal patterns that must be spelled out (§5 table + extras)
JOURNAL_ABBREV_PATTERNS: list[tuple[str, str]] = [
    (r"\bJ\. Mach\. Learn\. Res\.", "Journal of Machine Learning Research"),
    (r"\bCommun\. ACM\b", "Communications of the ACM"),
    (r"\bIEEE Trans\. Pattern Anal\. Mach\. Intell\.",
     "IEEE Transactions on Pattern Analysis and Machine Intelligence"),
    (r"\bNat\. Mach\. Intell\.", "Nature Machine Intelligence"),
    (r"\bNeural Comput\.", "Neural Computation"),
    (r"\bProc\. IEEE\b", "Proceedings of the IEEE"),
    (r"\bACM Comput\. Surv\.", "ACM Computing Surveys"),
    (r"\bJ\. ACM\b", "Journal of the ACM"),
    (r"\bIEEE Trans\. Comput\.", "IEEE Transactions on Computers"),
    (r"\bIEEE/ACM Trans\. Netw\.", "IEEE/ACM Transactions on Networking"),
    (r"\bACM SIGOPS Oper\. Syst\. Rev\.", "ACM SIGOPS Operating Systems Review"),
    (r"\bComput\. Surv\.\b", "ACM Computing Surveys"),
    (r"\bArtif\. Intell\.\b", "Artificial Intelligence"),
    (r"\bJ\. Stat\. Mech\.", "Journal of Statistical Mechanics"),
    (r"\bPhys\. Rev\. Lett\.", "Physical Review Letters"),
    (r"\bPhys\. Rev\. [A-Z]\b", "Physical Review (series)"),
]

# Canonical publishers (warn if not in this set — may be OK but flag for review)
CANONICAL_PUBLISHERS: set[str] = {
    "IEEE", "ACM", "ACM/IEEE", "PMLR", "OpenReview.net",
    "Curran Associates Inc.", "Curran Associates, Inc.", "Curran Associates",
    "Neural Information Processing Systems Foundation",
    "Neural Information Processing Systems Foundation, Inc.",
    "Neural Information Processing Systems Foundation, Inc. (NeurIPS)",
    "Association for Computational Linguistics", "USENIX Association", "USENIX",
    "Association for Computing Machinery", "Association for Computing Machinery (ACM)",
    "mlsys.org", "CIDR", "AAAI Press", "Springer", "Elsevier",
    "Nature Publishing Group", "AAAS", "arXiv", "Schloss Dagstuhl",
    "American Association for the Advancement of Science (AAAS)",
    "MIT Press", "The MIT Press", "Cambridge University Press", "Oxford University Press",
    "Harvard University Press", "Princeton University Press",
    "Morgan Kaufmann", "Morgan Kaufmann Publishers",
    "Morgan & Claypool", "Morgan & Claypool Publishers",
    "Wiley", "John Wiley & Sons", "Wiley-IEEE Press", "Wiley-Interscience",
    "O'Reilly Media", "Addison-Wesley", "Addison-Wesley Press",
    "Manning", "Manning Publications", "Academic Press",
    "Chapman & Hall", "Chapman & Hall/CRC", "Chapman and Hall/CRC", "CRC Press",
    "No Starch Press", "Apress", "Basic Books", "Pragmatic Bookshelf",
    "University of Chicago Press", "Public Library of Science", "PLOS", "PLOS ONE",
    "Robotics: Science and Systems Foundation", "VLDB Endowment",
    "SIAM", "Society for Industrial and Applied Mathematics (SIAM)",
    "Society for Industrial & Applied Mathematics (SIAM)",
    "Viking Penguin", "Science Research Council",
    "Dartmouth College", "Microsoft Research",
    "Carnegie Mellon University", "University of Toronto", "Stanford University",
    "Google Research", "Uber Engineering Blog", "VentureBeat",
    "IEEE Computer Society", "ISCA", "Sage Publications", "SAGE Publications", "Routledge",
    "Frontiers Media S.A.", "American Statistical Association", "Pearson", "Prentice Hall",
    "Internet Society", "Farrar, Straus and Giroux", "NATO Science Committee",
    # 2026-10-13: Nissenbaum, Privacy in Context (DOI 10.1515/9780804772891),
    # cited by Vol IV's responsibility chapter, is a Stanford University Press book.
    "Stanford University Press",
    # 2026-09-29: RSS proceedings (DOI prefix 10.15607) are published by the
    # RSS Foundation per Crossref; Vol IV cites them heavily.
    "Robotics: Science and Systems Foundation",
}


# ─── Data model ──────────────────────────────────────────────────────────────

@dataclass
class Field:
    """One field inside a BibTeX entry."""
    name: str
    value: str
    quote_style: str  # '"', '{', or 'raw' (for integers)

    def formatted(self, indent: str = "  ", align_col: int = 16) -> str:
        """Render this field as a canonical line.

        Uses brace-quoted form `{...}` to match the repo convention
        (the shared book references.bib is brace-quoted) and the existing
        bibtex-tidy pre-commit hook (--curly flag). Integer values
        (raw quote_style) are emitted without any quoting.
        """
        name_padded = self.name.ljust(align_col)
        if self.quote_style == "raw":
            return f"{indent}{name_padded} = {self.value},"
        # Brace-quoted form for all string values
        return f"{indent}{name_padded} = {{{self.value}}},"


@dataclass
class Entry:
    """One BibTeX entry (@inproceedings{...}, @article{...}, etc.)."""
    entry_type: str  # lowercase: "inproceedings", "article", ...
    key: str
    fields: list[Field]
    raw: str  # original text span for diff/debug
    start_line: int  # 1-indexed

    def get(self, name: str) -> Optional[Field]:
        """Return the first field whose name matches case-insensitively, or None."""
        for f in self.fields:
            if f.name.lower() == name.lower():
                return f
        return None

    def has(self, name: str) -> bool:
        """Return True if the entry has a field with this name (case-insensitive)."""
        return self.get(name) is not None


@dataclass
class Violation:
    """A lint violation against the §5 rules."""
    entry_key: str
    entry_line: int
    severity: str  # "error", "warning", "info"
    rule: str
    message: str
    fixable: bool = False


# ─── Parser (stateful, brace-counting, handles nested braces) ───────────────

_ENTRY_START_RE = re.compile(r"@(\w+)\s*\{")
_BRACE_RE = re.compile(r"[{}]")


def parse_bib(text: str) -> tuple[list[Entry], list[str]]:
    """Parse a BibTeX file into entries and preamble passthrough chunks.

    Returns (entries, preamble_chunks). Preamble chunks are anything
    between entries that is not an @entry — comments, @string defs,
    @preamble defs, blank lines. We preserve them verbatim so --fix
    never loses content.
    """
    entries: list[Entry] = []
    preamble_chunks: list[str] = []

    # State: track cursor position and monotonically advancing line counter
    # so start_line computation stays O(N) total across the file.
    i = 0
    n = len(text)
    last_chunk_start = 0
    counted_pos = 0
    line_no = 1

    while i < n:
        # Skip to next @
        at_pos = text.find("@", i)
        if at_pos == -1:
            # Trailing non-entry content
            if last_chunk_start < n:
                preamble_chunks.append(text[last_chunk_start:n])
            break
        i = at_pos

        # Capture any pre-@ content as a preamble chunk
        if i > last_chunk_start:
            preamble_chunks.append(text[last_chunk_start:i])

        # Match @type{ at offset i without slicing text
        m = _ENTRY_START_RE.match(text, i)
        if not m:
            # Lone @, treat as content
            i += 1
            last_chunk_start = i - 1
            continue

        entry_type = m.group(1).lower()
        entry_start = i
        body_brace_pos = m.end() - 1  # position of opening '{'

        # Advance line counter to entry_start in O(delta) without slicing text.
        if entry_start > counted_pos:
            line_no += text.count("\n", counted_pos, entry_start)
            counted_pos = entry_start
        start_line = line_no

        # Find matching close brace via brace counting.
        # At the entry-boundary level, we only care about { and }. Double
        # quotes inside field values don't affect the outer structure —
        # particularly because LaTeX accent macros like \"{o} (for ö) and
        # \'{e} (for é) contain characters that look like quote delimiters
        # but are just characters inside brace-quoted values. Ignoring
        # quotes at this level is exact because BibTeX entry structure is
        # defined by balanced braces only.
        depth = 1
        j = body_brace_pos
        for bm in _BRACE_RE.finditer(text, body_brace_pos + 1):
            if bm.group(0) == "{":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    j = bm.start()
                    break

        if depth != 0:
            raise ValueError(
                f"Unbalanced braces starting at line {start_line}"
            )

        entry_end = j + 1  # include closing '}'
        raw_entry = text[entry_start:entry_end]

        if entry_type in ("string", "preamble", "comment"):
            # Pass through verbatim as a preamble chunk
            preamble_chunks.append(raw_entry)
        else:
            entry = _parse_entry_body(
                raw_entry, entry_type, body_brace_pos - entry_start, start_line
            )
            entries.append(entry)

        i = entry_end
        last_chunk_start = i

    return entries, preamble_chunks


def _parse_entry_body(
    raw: str, entry_type: str, body_brace_offset: int, start_line: int
) -> Entry:
    """Parse the body of a single entry (key, field=value, ...)."""
    # raw spans from '@' through final '}'
    # body_brace_offset is the position of '{' within raw
    body = raw[body_brace_offset + 1 : -1]  # strip outer {}

    parts = _split_at_top_level_commas(body)
    if not parts:
        raise ValueError(f"Empty entry body at line {start_line}")

    key = parts[0].strip()
    if not key:
        raise ValueError(f"Missing citekey at line {start_line}")

    fields: list[Field] = []
    for part in parts[1:]:
        if "=" not in part:
            continue
        name, _, value = part.partition("=")
        name = name.strip()
        value = value.strip()
        if not name:
            continue

        # Determine quote style and extract inner value
        quote_style: str
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            inner = value[1:-1]
            quote_style = '"'
        elif value.startswith("{") and value.endswith("}") and len(value) >= 2:
            # Must verify braces are balanced (not "{...}{...}")
            depth = 0
            balanced = True
            for k, c in enumerate(value):
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0 and k < len(value) - 1:
                        balanced = False
                        break
            if balanced:
                inner = value[1:-1]
                quote_style = "{"
            else:
                inner = value
                quote_style = "raw"
        else:
            inner = value
            quote_style = "raw"

        fields.append(Field(name=name, value=inner, quote_style=quote_style))

    return Entry(
        entry_type=entry_type,
        key=key,
        fields=fields,
        raw=raw,
        start_line=start_line,
    )


def _split_at_top_level_commas(body: str) -> list[str]:
    """Split a comma-separated list while respecting braces and quotes.

    Tracks both brace depth AND "..."-quoted string state. Recognizes
    backslash-escaped quotes (`\\"`) as part of the content, NOT as
    string delimiters — this is critical because LaTeX accent macros
    like `\\"{o}` (for ö) contain a double quote that would otherwise
    flip the state incorrectly inside brace-quoted author fields.
    """
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    in_dquote = False
    i = 0
    while i < len(body):
        c = body[i]
        if depth > 0:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            current.append(c)
        elif in_dquote:
            if c == '"' and (i == 0 or body[i - 1] != "\\"):
                in_dquote = False
            current.append(c)
        elif c == '"' and (i == 0 or body[i - 1] != "\\"):
            in_dquote = True
            current.append(c)
        elif c == "{":
            depth = 1
            current.append(c)
        elif c == "}":
            depth -= 1
            current.append(c)
        elif c == ",":
            parts.append("".join(current))
            current = []
        else:
            current.append(c)
        i += 1
    if current:
        tail = "".join(current).strip()
        if tail:
            parts.append(tail)
    return parts


# ─── §5 heuristics (see the project prose style guide Bibliography Hygiene) ──


def _arxiv_or_preprint_journal(value: str) -> bool:
    """True if `journal` clearly denotes a preprint / non-volume venue."""
    v = value.lower()
    if "arxiv" in v:
        return True
    if "biorxiv" in v or "medrxiv" in v:
        return True
    if "ssrn" in v:
        return True
    if "preprint" in v and "arxiv" in v:
        return True
    return False


def _bib_field_appears_all_caps(value: str, min_letters: int = 18) -> bool:
    """Heuristic: pasted / publisher metadata in ALL CAPS (§5 sentence / mixed case)."""
    if not value or "$" in value:
        return False
    upper = sum(1 for c in value if c.isalpha() and c.isupper())
    lower = sum(1 for c in value if c.isalpha() and c.islower())
    total = upper + lower
    if total < min_letters:
        return False
    return (upper / total) >= 0.88 and lower == 0


# Title case function words: when capitalized after a word ending in a lowercase
# letter, §5 sentence case usually lowercases them ("learning and X" not
# "learning And X") — nudge only, not a hard error (proper-noun lines exist).
_MID_TITLE_FUNC_WORDS = re.compile(
    r"(?<=[a-z0-9)\]\'\"\}])\s+"
    r"(The|And|Or|For|Of|In|On|At|To|As|By|From|Into|Over|With|"
    r"About|An|But|Nor|So|Yet|Vs\.?|Via)\b",
)


def _split_bibtex_names(value: str) -> list[str]:
    """Split a BibTeX name list on top-level `and` separators."""
    names: list[str] = []
    current: list[str] = []
    depth = 0
    i = 0
    while i < len(value):
        c = value[i]
        if c == "{":
            depth += 1
            current.append(c)
            i += 1
            continue
        if c == "}":
            depth = max(depth - 1, 0)
            current.append(c)
            i += 1
            continue
        if (
            depth == 0
            and value[i : i + 5].lower() == " and "
        ):
            names.append("".join(current))
            current = []
            i += 5
            continue
        current.append(c)
        i += 1
    names.append("".join(current))
    return names


def _is_empty_bibtex_name(value: str) -> bool:
    """True when a BibTeX name segment is empty after wrappers are removed."""
    cleaned = value.strip().strip("{}").strip()
    return not cleaned


def _unsupported_bib_field_chars(value: str) -> list[str]:
    """Return field characters that are fragile in production PDF bibliography builds."""
    bad: list[str] = []
    for ch in value:
        if ch in "\n\r\t":
            continue
        category = unicodedata.category(ch)
        # Hard fail control/private/surrogate codepoints and emoji-like
        # supplementary symbols. Ordinary accented names are allowed.
        if category.startswith("C") or (ord(ch) >= 0x1F000 and category == "So"):
            if ch not in bad:
                bad.append(ch)
    return bad


def _title_suspect_titlecase_function_word(value: str) -> bool:
    """True if a common function word looks title-cased mid-title (§5 sentence case)."""
    return _MID_TITLE_FUNC_WORDS.search(value) is not None


# ─── Validator ───────────────────────────────────────────────────────────────

def validate_entry(entry: Entry) -> list[Violation]:
    """Run §5 validation rules against one entry."""
    v: list[Violation] = []

    # Rule 1: required fields per entry type.
    # Field equivalencies (biblatex conventions accepted as
    # satisfying classic bibtex field names):
    #   - `date` satisfies `year` (biblatex uses ISO-8601 dates)
    #   - `editor` satisfies `author` for @book (editor-only volumes)
    req = REQUIRED_FIELDS.get(entry.entry_type, [])
    for rf in req:
        if entry.has(rf):
            continue
        # biblatex `date` satisfies `year`
        if rf == "year" and entry.has("date"):
            continue
        # @book accepts editor instead of author
        if rf == "author" and entry.entry_type == "book":
            if entry.has("editor"):
                continue
        v.append(Violation(
            entry.key, entry.start_line, "error",
            "missing-required-field",
            f"@{entry.entry_type} missing required field `{rf}`",
        ))

    # Rule 2: forbidden fields
    for f in entry.fields:
        if f.name.lower() in FORBIDDEN_FIELDS:
            v.append(Violation(
                entry.key, entry.start_line, "warning",
                "forbidden-field",
                f"field `{f.name}` is forbidden by §5 "
                f"(MIT Press round 1 cleanup); should be removed "
                f"or converted (organization → publisher, address → delete)",
                fixable=(f.name.lower() in ("organization", "address")),
            ))
        bad_chars = _unsupported_bib_field_chars(f.value)
        if bad_chars:
            escaped = ", ".join(f"U+{ord(ch):04X}" for ch in bad_chars)
            v.append(Violation(
                entry.key, entry.start_line, "error",
                "unsupported-field-glyph",
                f"field `{f.name}` contains production-fragile glyph(s) "
                f"{escaped}; remove the glyph or replace it with plain text "
                f"so BibLaTeX/PDF builds are deterministic",
            ))

    # Rule 3: journal name must not be abbreviated
    j = entry.get("journal")
    if j:
        for pat, expanded in JOURNAL_ABBREV_PATTERNS:
            if re.search(pat, j.value):
                v.append(Violation(
                    entry.key, entry.start_line, "warning",
                    "journal-abbreviated",
                    f"journal `{j.value}` looks abbreviated; "
                    f"should be `{expanded}` per §5",
                ))

    # Rule 4: publisher should be in canonical set (warning only)
    p = entry.get("publisher")
    if p and p.value not in CANONICAL_PUBLISHERS:
        v.append(Violation(
            entry.key, entry.start_line, "info",
            "publisher-not-canonical",
            f"publisher `{p.value}` is not in the canonical set; "
            f"verify it matches §5's publisher mapping table",
        ))

    # Rule 5: author field rules
    a = entry.get("author")
    if a:
        names = _split_bibtex_names(a.value)
        if any(_is_empty_bibtex_name(name) for name in names):
            v.append(Violation(
                entry.key, entry.start_line, "error",
                "author-empty-name-segment",
                "author list contains an empty `and` segment; biber treats "
                "this as a malformed name and may skip the entry",
            ))
        # Rule 5a: no "et al." in bib entries
        if re.search(r"\bet al\b", a.value, re.IGNORECASE):
            v.append(Violation(
                entry.key, entry.start_line, "error",
                "author-et-al",
                "author list contains `et al.`; §5 requires complete "
                "author lists (no truncation in the .bib entry)",
            ))
        # Rule 5b: no em-dash repeat-author shorthand
        if "---" in a.value or "—" in a.value:
            v.append(Violation(
                entry.key, entry.start_line, "error",
                "author-em-dash",
                "author list uses em-dash repeat shorthand; §5 requires "
                "the full author list on every entry",
            ))
        # Rule 5c: initial-only first names (heuristic: single cap + period)
        # Matches "Shallue, C. J." or "Shallue, C." pattern
        if re.search(r",\s+[A-Z]\.(?:\s+[A-Z]\.)*(?:\s+and\b|$|\s*,)", a.value):
            v.append(Violation(
                entry.key, entry.start_line, "warning",
                "author-initials-only",
                "author list uses initials for some first names; §5 "
                "prefers full first names when discoverable",
            ))

    # Rule 6: pages format (en-dash via --)
    pg = entry.get("pages")
    if pg and pg.value:
        if "-" in pg.value and "--" not in pg.value:
            # Single hyphen — should be double
            v.append(Violation(
                entry.key, entry.start_line, "warning",
                "pages-single-hyphen",
                f"pages `{pg.value}` uses single hyphen; "
                f"§5 requires `--` (en-dash) between start and end",
                fixable=True,
            ))

    # Rule 7: DOI must not include https:// prefix
    d = entry.get("doi")
    if d and d.value:
        if d.value.startswith("http://") or d.value.startswith("https://"):
            v.append(Violation(
                entry.key, entry.start_line, "warning",
                "doi-with-prefix",
                f"doi `{d.value}` includes URL prefix; "
                f"§5 requires bare DOI (no https://doi.org/)",
                fixable=True,
            ))

    # Rule 8a — title: no trailing period (§5 Field content rules → `title`)
    tit = entry.get("title")
    if tit and tit.value.rstrip().endswith("."):
        tail = tit.value.rstrip()
        if not tail.endswith("..."):
            v.append(Violation(
                entry.key, entry.start_line, "warning",
                "title-trailing-period",
                "title ends with `.`; §5 prefers no trailing period on titles",
            ))

    if tit and _bib_field_appears_all_caps(tit.value):
        v.append(Violation(
            entry.key, entry.start_line, "warning",
            "title-appears-all-caps",
            "title is almost entirely uppercase; §5 uses sentence case with `{...}` "
            "to protect acronyms — consider fixing pasted metadata",
        ))

    if tit and _title_suspect_titlecase_function_word(tit.value):
        v.append(Violation(
            entry.key, entry.start_line, "info",
            "title-suspect-titlecase-function",
            "title may be in Title Case: §5 prefers sentence case; verify "
            "capitalized The/And/... mid-title (ignore if intentional name)",
        ))

    bt0 = entry.get("booktitle")
    if entry.entry_type in ("inproceedings", "incollection") and bt0:
        if _bib_field_appears_all_caps(bt0.value, min_letters=14):
            v.append(Violation(
                entry.key, entry.start_line, "warning",
                "booktitle-appears-all-caps",
                "booktitle is almost entirely uppercase; expand to full proceedings "
                "name per §5 (or fix pasted metadata)",
            ))
        btv = bt0.value
        if "(" not in btv and len(btv) >= 6:
            s = btv.replace("{", " ").replace("}", " ")
            s = re.sub(r"[\s,]+", " ", s).strip()
            wds = s.split() if s else []
            if len(wds) <= 3 and all(len(x) >= 2 and re.match(r"^[A-Za-z-]+$", x) for x in wds):
                v.append(Violation(
                    entry.key, entry.start_line, "info",
                    "booktitle-suspect-acronym-only",
                    "booktitle is very short and has no `(...)`; §5 wants full name "
                    "plus (ACRONYM) when applicable — verify (workshops can differ)",
                ))

    # (booktitle year vs official proceedings strings: §5 says omit year, but
    # DBLP/IEEE export strings often include it — not linted; fix editorially when
    # touching an entry.)

    # Rule 8b — @article should carry `volume` when not a preprint journal (§5 table)
    if entry.entry_type == "article" and not entry.has("volume"):
        jf = entry.get("journal")
        jv = jf.value if jf else ""
        if jv and not _arxiv_or_preprint_journal(jv):
            v.append(Violation(
                entry.key, entry.start_line, "warning",
                "article-missing-volume",
                "@article missing `volume`; §5 lists volume as required for journal "
                "articles (omit only for genuine preprint-style `journal` values)",
            ))

    # Rule 8c — pages: no p./pp. prefix (§5 → `pages`)
    if pg and pg.value:
        pval = pg.value.strip()
        if re.match(r"^(?:pp?\.)\s*", pval, re.IGNORECASE):
            v.append(Violation(
                entry.key, entry.start_line, "warning",
                "pages-has-prefix",
                "pages should be bare range like `123--145`; §5 says omit `p.` / `pp.`",
            ))

    # Rule 8 (field order) is intentionally not enforced by bib_lint.
    # The bibtex-tidy pre-commit hook uses --sort-fields to canonicalize
    # field order automatically. Duplicating that logic here would
    # produce double the noise and risk fighting bibtex-tidy's output.
    # bib_lint owns semantic validation; bibtex-tidy owns format.

    return v


# ─── Formatter (auto-fix) ────────────────────────────────────────────────────

def format_entry(
    entry: Entry, indent: str = "  ", align_col: int = 16
) -> str:
    """Render an entry in canonical §5 form.

    - Preserves the insertion order of fields (bibtex-tidy will
      canonicalize field order at pre-commit time; bib_lint's job
      is semantic validation, not field reordering)
    - Two-space indent, aligned '=' column
    - Brace-quoted form `{...}` to match repo convention
    - Trailing comma on every field
    - Fields that are FORBIDDEN (organization, address) are DROPPED
      per §5 MIT Press round 1 cleanup rules

    Content is preserved byte-exact; only formatting changes.
    """
    fields_out: list[Field] = []
    for f in entry.fields:
        if f.name.lower() in FORBIDDEN_FIELDS:
            continue  # drop per §5
        fields_out.append(f)

    lines = [f"@{entry.entry_type}{{{entry.key},"]
    for f in fields_out:
        lines.append(f.formatted(indent=indent, align_col=align_col))
    lines.append("}")
    return "\n".join(lines)


def format_file(text: str) -> tuple[str, list[Violation]]:
    """Parse, validate, and re-emit a whole .bib file.

    Returns (formatted_text, violations). Violations are reported
    against the PRE-format file so line numbers match the source.
    """
    entries, preamble_chunks = parse_bib(text)
    all_violations: list[Violation] = []
    for e in entries:
        all_violations.extend(validate_entry(e))

    # Re-emit: preserve any leading preamble, then entries with blank
    # lines between them. We emit in original order.
    out_parts: list[str] = []
    if preamble_chunks and preamble_chunks[0].strip():
        out_parts.append(preamble_chunks[0].rstrip() + "\n\n")
    for e in entries:
        out_parts.append(format_entry(e))
        out_parts.append("\n\n")
    # Strip trailing double blank
    result = "".join(out_parts).rstrip() + "\n"
    return result, all_violations


# ─── Apply helper (used by the batch review sweep apply step) ────────────────

def apply_fields(
    file_text: str,
    entry_key: str,
    entry_type: str,
    new_fields: list[tuple[str, str]],
    replace_existing: bool = False,
) -> str:
    """Safely insert new fields into an entry.

    This is the SAFE alternative to regex-based field insertion. It
    parses the file, locates the entry, adds the new fields, and
    re-emits the whole file in canonical form.

    Arguments:
        file_text: full .bib file contents
        entry_key: citekey of the target entry
        entry_type: entry type (for disambiguation; case-insensitive)
        new_fields: list of (name, value) tuples to add
        replace_existing: if True, overwrite existing fields with same
            name; if False, skip fields that already exist

    Returns the updated file text (in canonical format).
    """
    entries, preamble_chunks = parse_bib(file_text)
    found = False
    for e in entries:
        if e.key == entry_key and e.entry_type == entry_type.lower():
            found = True
            existing_names = {f.name.lower() for f in e.fields}
            for name, value in new_fields:
                nm = name.lower()
                if nm in existing_names:
                    if replace_existing:
                        # Replace in-place
                        for idx, f in enumerate(e.fields):
                            if f.name.lower() == nm:
                                e.fields[idx] = Field(
                                    name=name,
                                    value=str(value),
                                    quote_style='"' if not isinstance(value, int) else "raw",
                                )
                                break
                    continue
                e.fields.append(Field(
                    name=name,
                    value=str(value),
                    quote_style='"' if not isinstance(value, int) else "raw",
                ))
            break
    if not found:
        raise KeyError(f"Entry `{entry_key}` not found in file")

    # Re-emit (preamble + entries in order)
    out_parts: list[str] = []
    if preamble_chunks and preamble_chunks[0].strip():
        out_parts.append(preamble_chunks[0].rstrip() + "\n\n")
    for e in entries:
        out_parts.append(format_entry(e))
        out_parts.append("\n\n")
    return "".join(out_parts).rstrip() + "\n"


# ─── CLI ─────────────────────────────────────────────────────────────────────

def report_violations(path: Path, violations: list[Violation]) -> None:
    """Print violations grouped by severity."""
    if not violations:
        print(f"  {path}: OK")
        return
    errs = [v for v in violations if v.severity == "error"]
    warns = [v for v in violations if v.severity == "warning"]
    infos = [v for v in violations if v.severity == "info"]
    print(f"  {path}: {len(errs)} errors, {len(warns)} warnings, {len(infos)} info")
    for v in errs:
        print(f"    ERROR {v.entry_key}:{v.entry_line} [{v.rule}] {v.message}")
    for v in warns:
        print(f"    WARN  {v.entry_key}:{v.entry_line} [{v.rule}] {v.message}")
    for v in infos[:10]:  # cap info to avoid flooding
        print(f"    INFO  {v.entry_key}:{v.entry_line} [{v.rule}] {v.message}")
    if len(infos) > 10:
        print(f"    ... and {len(infos) - 10} more info items")


def find_all_bib_files() -> list[Path]:
    """Walk the repo and return all tracked .bib files, deduplicated by real path."""
    import subprocess
    out = subprocess.check_output(
        ["git", "ls-files", "*.bib"], cwd=Path.cwd()
    ).decode()
    seen: set[Path] = set()
    result: list[Path] = []
    for p in out.splitlines():
        p_str = p.strip()
        if not p_str:
            continue
        path = Path(p_str)
        try:
            real = path.resolve()
        except Exception:
            real = path
        if real not in seen:
            seen.add(real)
            result.append(path)
    return result


def main() -> int:
    """Command-line entry point for linting, fixing, and baselining .bib files.

    Targets are the positional files, or every git-tracked ``.bib`` with
    ``--all``; with neither, help is printed and 2 is returned. ``--fix``
    rewrites non-canonical files in place. ``--baseline`` and
    ``--style-baseline`` write their allow-list files and return 0.
    ``--check`` reports only errors absent from the baseline allow-list and
    returns 1 if any remain. The default report mode prints every violation
    and returns 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help=".bib files to process")
    parser.add_argument("--all", action="store_true",
                        help="process all tracked .bib files in the repo")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="validate only; exit 1 on any NEW error "
                      "(errors in the baseline allow-list are grandfathered)")
    mode.add_argument("--fix", action="store_true",
                      help="rewrite files in canonical form")
    mode.add_argument("--report", action="store_true",
                      help="print detailed violation report (default)")
    mode.add_argument("--baseline", action="store_true",
                      help="regenerate the baseline allow-list from "
                      "current violations; grandfathers all current errors")
    mode.add_argument("--style-baseline", action="store_true",
                      help="regenerate the style allow-list from current "
                      "warning/info violations")
    args = parser.parse_args()

    if args.all:
        targets = find_all_bib_files()
    else:
        targets = [Path(f) for f in args.files]

    if not targets:
        parser.print_help()
        return 2

    mode_str = (
        "check" if args.check else
        "fix" if args.fix else
        "style-baseline" if args.style_baseline else
        "baseline" if args.baseline else
        "report"
    )
    print(f"bib_lint: {mode_str} mode, {len(targets)} file(s)")

    total_errors = 0
    total_new_errors = 0  # errors NOT in baseline
    total_warnings = 0
    total_fixed = 0
    all_violations_for_baseline: list[tuple[str, Violation]] = []
    all_violations_for_style_baseline: list[tuple[str, Violation]] = []
    baseline = load_baseline()

    for path in targets:
        if not path.exists():
            print(f"  {path}: MISSING")
            total_errors += 1
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            print(f"  {path}: READ ERROR {exc}")
            total_errors += 1
            continue

        try:
            entries, _ = parse_bib(text)
        except ValueError as exc:
            print(f"  {path}: PARSE ERROR {exc}")
            total_errors += 1
            continue

        violations: list[Violation] = []
        for e in entries:
            violations.extend(validate_entry(e))

        errs = [v for v in violations if v.severity == "error"]
        warns = [v for v in violations if v.severity == "warning"]
        total_errors += len(errs)
        total_warnings += len(warns)

        # For --baseline mode, collect all violations keyed by file
        fp_str = baseline_file_key(path)
        if args.baseline:
            for v in violations:
                all_violations_for_baseline.append((fp_str, v))
        if args.style_baseline:
            for v in violations:
                all_violations_for_style_baseline.append((fp_str, v))

        # For --check mode, filter out baseline-allowed violations
        new_errs = errs
        if args.check:
            new_errs = [
                v for v in errs
                if (fp_str, v.entry_key, v.rule) not in baseline
            ]
            total_new_errors += len(new_errs)

        if args.fix:
            new_text, _ = format_file(text)
            if new_text != text:
                path.write_text(new_text, encoding="utf-8")
                total_fixed += 1
                print(f"  {path}: FIXED ({len(entries)} entries)")
            else:
                print(f"  {path}: already canonical ({len(entries)} entries)")
        elif args.check:
            if new_errs:
                report_violations(path, new_errs)
        elif args.baseline:
            pass  # handled after loop
        elif args.style_baseline:
            pass  # handled after loop
        else:
            report_violations(path, violations)

    if args.baseline:
        save_baseline(all_violations_for_baseline)
        n_err = sum(
            1 for _, v in all_violations_for_baseline
            if v.severity == "error"
        )
        print(
            f"\nBaseline written to {ALLOW_LIST_PATH.name}: "
            f"{n_err} errors grandfathered"
        )
        return 0

    if args.style_baseline:
        save_style_baseline(all_violations_for_style_baseline)
        n_style = sum(
            1 for _, v in all_violations_for_style_baseline
            if v.severity in STYLE_BASELINE_SEVERITIES
        )
        print(
            f"\nStyle baseline written to {STYLE_ALLOW_LIST_PATH.name}: "
            f"{n_style} warning/info violations grandfathered"
        )
        return 0

    if args.check:
        grandfathered = total_errors - total_new_errors
        print(
            f"\nTotal: {total_new_errors} NEW errors ({grandfathered} grandfathered), "
            f"{total_warnings} warnings"
        )
        if total_new_errors > 0:
            return 1
        return 0

    print(f"\nTotal: {total_errors} errors, {total_warnings} warnings, {total_fixed} fixed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
