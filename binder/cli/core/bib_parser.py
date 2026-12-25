"""Shared BibTeX parser, formatter, and ledger hash helpers for Binder core.

Owns the canonical BibTeX data model (``Field``, ``Entry``), O(N) brace-counting
parser (``parse_bib``), canonical entry formatter (``format_entry``), and
whitespace-normalized SHA-256 ledger hashing (``compute_entry_hash``,
``verify_entry_against_manifest``).

Zero imports from ``cli/checks/`` or ``cli/commands/`` so core modules
(``bib_gateway``, ``bib_mechanical``) never invert layer boundaries.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from binder.cli.core.rule_files import rule_data

_DEFAULT_FORBIDDEN_FIELDS: set[str] = {
    "address",
    "organization",
    "x-no-doi",
    "x-verified",
    "x-verified-by",
    "x-verified-source",
    "x-verified-status",
}

_DEFAULT_JOURNAL_ABBREVS: list[tuple[str, str]] = [
    (r"\bJ\. Mach\. Learn\. Res\.", "Journal of Machine Learning Research"),
    (r"\bCommun\. ACM\b", "Communications of the ACM"),
    (
        r"\bIEEE Trans\. Pattern Anal\. Mach\. Intell\.",
        "IEEE Transactions on Pattern Analysis and Machine Intelligence",
    ),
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


def forbidden_fields() -> set[str]:
    """Return forbidden BibTeX field names from ``bib_terms.yaml``."""
    raw = rule_data("bib_terms.yaml").get("forbidden_fields")
    if isinstance(raw, list) and raw:
        return {str(x).lower() for x in raw}
    return set(_DEFAULT_FORBIDDEN_FIELDS)


def journal_abbrev_patterns() -> list[tuple[str, str]]:
    """Return ``(regex_pattern, full_journal_name)`` pairs from ``bib_terms.yaml``."""
    raw = rule_data("bib_terms.yaml").get("journal_abbrev_patterns")
    if isinstance(raw, list) and raw:
        return [
            (str(item["pattern"]), str(item["replacement"]))
            for item in raw
            if isinstance(item, dict) and item.get("pattern") and item.get("replacement")
        ]
    return list(_DEFAULT_JOURNAL_ABBREVS)


def required_bib_fields() -> dict[str, tuple[str, ...]]:
    """Return required fields per BibTeX entry type from ``bib_terms.yaml``."""
    raw = rule_data("bib_terms.yaml").get("required_fields")
    if isinstance(raw, dict) and raw:
        return {str(k): tuple(str(v) for v in vals) for k, vals in raw.items() if isinstance(vals, list)}
    return {
        "inproceedings": ("author", "title", "booktitle", "publisher", "year"),
        "article": ("author", "title", "journal", "year"),
        "book": ("title", "publisher", "year"),
        "incollection": ("author", "title", "booktitle", "publisher", "year"),
        "techreport": ("author", "title", "institution", "year"),
        "phdthesis": ("author", "title", "school", "year"),
        "mastersthesis": ("author", "title", "school", "year"),
        "misc": ("title",),
    }


def __getattr__(name: str):
    if name == "FORBIDDEN_FIELDS":
        return forbidden_fields()
    if name == "JOURNAL_ABBREV_PATTERNS":
        return journal_abbrev_patterns()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class Field:
    """One field inside a BibTeX entry."""

    name: str
    value: str
    quote_style: str  # '"', '{', or 'raw' (for integers)

    def formatted(self, indent: str = "  ", align_col: int = 16) -> str:
        """Render this field as a canonical line.

        Uses brace-quoted form ``{...}`` to match the repo convention
        (the shared book references.bib is brace-quoted) and the existing
        bibtex-tidy pre-commit hook (``--curly`` flag). Integer values
        (``raw`` quote_style) are emitted without any quoting.
        """
        name_padded = self.name.ljust(align_col)
        if self.quote_style == "raw":
            return f"{indent}{name_padded} = {self.value},"
        return f"{indent}{name_padded} = {{{self.value}}},"


@dataclass
class Entry:
    """One BibTeX entry (``@inproceedings{...}``, ``@article{...}``, etc.)."""

    entry_type: str  # lowercase: "inproceedings", "article", ...
    key: str
    fields: list[Field]
    raw: str         # original text span for diff/debug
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


_ENTRY_START_RE = re.compile(r"@(\w+)\s*\{")
_BRACE_RE = re.compile(r"[{}]")


def parse_bib(text: str) -> tuple[list[Entry], list[str]]:
    """Parse a BibTeX file into entries and preamble passthrough chunks.

    Returns ``(entries, preamble_chunks)``. Preamble chunks are anything
    between entries that is not an ``@entry`` — comments, ``@string`` defs,
    ``@preamble`` defs, blank lines. Preserved verbatim so auto-formatters
    never lose content.
    """
    entries: list[Entry] = []
    preamble_chunks: list[str] = []

    i = 0
    n = len(text)
    last_chunk_start = 0
    counted_pos = 0
    line_no = 1

    while i < n:
        at_pos = text.find("@", i)
        if at_pos == -1:
            if last_chunk_start < n:
                preamble_chunks.append(text[last_chunk_start:n])
            break
        i = at_pos

        if i > last_chunk_start:
            preamble_chunks.append(text[last_chunk_start:i])

        m = _ENTRY_START_RE.match(text, i)
        if not m:
            i += 1
            last_chunk_start = i - 1
            continue

        entry_type = m.group(1).lower()
        entry_start = i
        body_brace_pos = m.end() - 1  # position of opening '{'

        if entry_start > counted_pos:
            line_no += text.count("\n", counted_pos, entry_start)
            counted_pos = entry_start
        start_line = line_no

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

        entry_end = j + 1
        raw_entry = text[entry_start:entry_end]

        if entry_type in ("string", "preamble", "comment"):
            preamble_chunks.append(raw_entry)
        else:
            entry = _parse_entry_body(
                raw_entry, entry_type, body_brace_pos - entry_start, start_line
            )
            entries.append(entry)

        i = entry_end
        last_chunk_start = i

    return entries, preamble_chunks


def replace_entries(text: str, entries: Sequence[str]) -> str:
    """Return *text* with its entries replaced, in order, and everything between them kept.

    Entries with only white space between them end up one blank line apart. After comments
    there is no blank line, because bibtex-tidy removes it.
    """
    old, _ = parse_bib(text)
    if len(old) != len(entries):
        raise ValueError(f"{len(entries)} entries cannot replace {len(old)}")
    result, end = "", 0
    for before, after in zip(old, entries):
        start = text.index(before.raw, end)
        between = text[end:start]
        if between.strip():
            result += between.rstrip() + "\n"
        elif result:
            result += "\n\n"
        result += after
        end = start + len(before.raw)
    return (result + text[end:]).rstrip() + "\n"


def _parse_entry_body(
    raw: str, entry_type: str, body_brace_offset: int, start_line: int
) -> Entry:
    """Parse the body of a single entry (key, field=value, ...)."""
    body = raw[body_brace_offset + 1 : -1]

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

        quote_style: str
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            inner = value[1:-1]
            quote_style = '"'
        elif value.startswith("{") and value.endswith("}") and len(value) >= 2:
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

    Tracks both brace depth and ``"..."``-quoted string state. Recognizes
    backslash-escaped quotes (``\\"``) as part of the content, not as
    string delimiters — essential for LaTeX accent macros like ``\\"{o}``.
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


def format_entry(
    entry: Entry, indent: str = "  ", align_col: int = 16
) -> str:
    """Render an entry in canonical §5 form.

    Drops fields listed in ``FORBIDDEN_FIELDS`` and emits two-space indented,
    brace-quoted fields with trailing commas.
    """
    bad_fields = forbidden_fields()
    fields_out: list[Field] = []
    for f in entry.fields:
        if f.name.lower() in bad_fields:
            continue
        fields_out.append(f)

    lines = [f"@{entry.entry_type}{{{entry.key},"]
    for f in fields_out:
        lines.append(f.formatted(indent=indent, align_col=align_col))
    lines.append("}")
    return "\n".join(lines)


def compute_entry_hash(raw_text: str) -> str:
    """Compute canonical SHA-256 hash of whitespace-normalized BibTeX entry text."""
    normalized = re.sub(r"\s+", " ", raw_text.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_bib_entries(path: Path) -> tuple[list[Entry], list[str]]:
    """Read a UTF-8 ``.bib`` file from *path* and parse it via ``parse_bib``."""
    return parse_bib(Path(path).read_text(encoding="utf-8"))


def verify_entry_against_manifest(
    key: str,
    raw_entry: str,
    manifest: dict[str, Any],
) -> tuple[bool, str]:
    """Verify a BibTeX entry against the SHA-256 verification ledger.

    Accepts either a top-level manifest dict containing ``{"entries": {...}}``
    or a flat ``{citekey: record}`` mapping.

    Returns ``(ok, reason)`` where ``reason`` is ``"verified"`` on success or a
    short machine-readable diagnostic explaining the mismatch.
    """
    entries_map = manifest.get("entries") if isinstance(manifest.get("entries"), dict) else manifest
    record = entries_map.get(key)
    if not isinstance(record, dict):
        return False, f"missing from verification ledger: {key}"
    status = record.get("status")
    if status != "verified":
        return False, f"unverified ledger status for {key}: {status!r}"
    expected_hash = record.get("entry_hash")
    actual_hash = compute_entry_hash(raw_entry)
    if not expected_hash or actual_hash != expected_hash:
        return False, f"entry hash mismatch for {key} (expected {expected_hash}, got {actual_hash})"
    return True, "verified"
