"""
Native reference check: validate .bib entries against academic DBs (hallucinator).

Used by `binder check references --scope hallucinator`. Requires: pip install hallucinator bibtexparser
(or install optional extra: pip install -e ".[reference-check]").

Optional env: OPENALEX_KEY, S2_API_KEY. Note: Semantic Scholar allows 1 request/sec;
full runs with S2_API_KEY set will be slow; use --limit for quick tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus
from types import SimpleNamespace
from typing import Any, Collection, Dict, List, Mapping, Optional, Tuple

from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult

# Optional deps; fail at run time with clear message if missing
try:
    import bibtexparser
except ImportError:
    bibtexparser = None  # type: ignore[assignment]

try:
    from hallucinator import Reference, Validator, ValidatorConfig
except ImportError:
    Reference = Validator = ValidatorConfig = None  # type: ignore[assignment,misc]

MIN_TITLE_WORDS = 4
REPORT_TITLE = "Hallucinator reference check report"
NO_ENTRY = "no such entry"

# Default .bib paths, relative to the repository root.
DEFAULT_BIB_REL_PATHS = [
    "books/references.bib",
]

_CHILD_SCRIPT = r"""
import json, os, sys
from hallucinator import Reference, Validator, ValidatorConfig
ref_dict = json.loads(sys.argv[1])
ref = Reference(
    ref_dict["title"],
    authors=ref_dict.get("authors") or [],
    doi=ref_dict.get("doi"),
    arxiv_id=ref_dict.get("arxiv_id"),
)
config = ValidatorConfig()
if os.environ.get("OPENALEX_KEY"):
    config.openalex_key = os.environ["OPENALEX_KEY"]
if os.environ.get("S2_API_KEY"):
    config.s2_api_key = os.environ["S2_API_KEY"]
validator = Validator(config)
results = validator.check([ref])
r = results[0]
print(json.dumps([r.status, r.source or "", r.title]))
"""


def _to_ascii(s: str) -> str:
    """NFKD-decompose ``s`` and drop every non-ASCII character (accents become base letters)."""
    if not s:
        return s
    n = unicodedata.normalize("NFKD", s)
    return n.encode("ascii", "ignore").decode("ascii")


def _normalize_title(raw: str) -> str:
    """Remove BibTeX braces and collapse whitespace in a title."""
    if not raw:
        return ""
    t = re.sub(r"[\{\}]", "", raw)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _parse_authors(author_field: str) -> List[str]:
    """Return up to 15 ASCII family names from a BibTeX ``author`` field.

    Splits on ``and``; takes the part before the comma in "Family, Given" form
    and otherwise the whole name, with LaTeX commands and braces removed.
    """
    if not author_field or not author_field.strip():
        return []
    authors = []
    for part in re.split(r"\s+and\s+", author_field, flags=re.IGNORECASE):
        part = part.strip()
        if not part:
            continue
        if "," in part:
            family = part.split(",", 1)[0].strip()
        else:
            family = part
        family = re.sub(r"\\[a-z]+\{([^}]*)\}", r"\1", family)
        family = re.sub(r"[{}\\]", "", family).strip()
        family = _to_ascii(family)
        if family:
            authors.append(family)
    return authors[:15]


def _extract_arxiv_id(entry: dict) -> Optional[str]:
    """Return the arXiv ID from ``archiveprefix``/``eprint`` or an arxiv.org/abs URL, else None."""
    ap =(entry.get("archiveprefix") or "").strip().lower()
    eprint = (entry.get("eprint") or "").strip()
    if ap == "arxiv" and eprint:
        return eprint
    url = entry.get("url") or ""
    m = re.search(r"arxiv\.org/abs/(\d+\.\d+v?\d*)", url, re.IGNORECASE)
    if m:
        return m.group(1)
    return None


def _bib_entries_to_references(bib_path: Path) -> List[Tuple[str, Any]]:
    """Parse a .bib file into ``(citekey, hallucinator.Reference)`` pairs.

    The reference is None for an entry whose normalized title has fewer than
    ``MIN_TITLE_WORDS`` words, which is too few to look up. Titles are ASCII-folded; DOI and arXiv ID are passed when present.
    """
    with open(bib_path, encoding="utf-8", errors="replace") as f:
        bib_str = f.read()
    library = bibtexparser.parse_string(bib_str)
    # The parser sets aside an entry whose key repeats an earlier one. It still needs a lookup.
    repeated = [block.ignore_error_block for block in library.failed_blocks
                if isinstance(block, bibtexparser.model.DuplicateBlockKeyBlock)]
    parsed = sorted([*library.entries, *repeated], key=lambda block: block.start_line)
    out = []
    for block in parsed:
        key = block.key
        entry = {field.key.lower(): " ".join(str(field.value).split()) for field in block.fields}
        title = _normalize_title(entry.get("title", ""))
        if not title or len(title.split()) < MIN_TITLE_WORDS:
            out.append((key, None))
            continue
        title = _to_ascii(title)
        authors = _parse_authors(entry.get("author", ""))
        doi = (entry.get("doi") or "").strip() or None
        arxiv_id = _extract_arxiv_id(entry)
        ref = Reference(title=title, authors=authors, doi=doi, arxiv_id=arxiv_id)
        out.append((key, ref))
    return out


def _dedupe_refs(items: List[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
    """Keep the first of the entries that ask for the same lookup, preserving order."""
    seen: set = set()
    out = []
    for key, ref in items:
        sig = _fingerprint(ref)
        if sig in seen:
            continue
        seen.add(sig)
        out.append((key, ref))
    return out


def _validate_resilient(keys: List[str], refs: List[Any], console: Optional[Any]) -> List[Any]:
    """Validate each reference in its own Python subprocess so one crash cannot abort the run.

    Each child runs ``_CHILD_SCRIPT`` with a 90-second timeout. A timeout, a
    nonzero exit, or an answer that is not understood yields an ``error`` result. Returns
    namespaces with ``status``, ``title``, and ``source``, and prints one
    progress line per reference when ``console`` is given.
    """
    results = []
    n = len(refs)
    key_w = min(36, max(12, max(len(k) for k in keys) if keys else 12))
    for i, (key, ref) in enumerate(zip(keys, refs)):
        payload = {
            "title": ref.title,
            "authors": ref.authors,
            "doi": ref.doi,
            "arxiv_id": ref.arxiv_id,
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _CHILD_SCRIPT, json.dumps(payload)],
                capture_output=True,
                text=True,
                timeout=90,
                env=os.environ,
            )
        except subprocess.TimeoutExpired:
            results.append(SimpleNamespace(status="error", title=ref.title, source="timeout"))
            if console:
                console.print(f"  [{i+1:>{len(str(n))}}/{n}]  {key[:key_w]:<{key_w}}  ! error (timeout)")
            continue
        if proc.returncode != 0 or not proc.stdout.strip():
            results.append(SimpleNamespace(status="error", title=ref.title, source="validator crash"))
            if console:
                console.print(f"  [{i+1:>{len(str(n))}}/{n}]  {key[:key_w]:<{key_w}}  ! error (crash)")
            continue
        try:  # the answer is the last line; the validator may print others before it
            status, source, title_out = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, TypeError):
            status, source, title_out = "error", "answer not understood", ref.title
        if status not in ("verified", "not_found", "author_mismatch"):
            status = "error"
        results.append(SimpleNamespace(status=status, title=title_out, source=source))
        if console:
            icon = {"verified": "\u2713", "not_found": "?", "author_mismatch": "~"}.get(status, "!")
            src = f" ({source})" if source else ""
            if status == "verified":
                console.print(f"  [{i+1:>{len(str(n))}}/{n}]  {key[:key_w]:<{key_w}}  {icon} verified{src}")
            else:
                console.print(f"  [{i+1:>{len(str(n))}}/{n}]  {key[:key_w]:<{key_w}}  {icon} {status}{src}")
    return results


def _fingerprint(ref: Any) -> str:
    """Identify what is looked up for a reference, so that a changed entry is checked again."""
    fields = json.dumps([ref.title, ref.authors, ref.doi, ref.arxiv_id])
    return hashlib.sha256(fields.encode()).hexdigest()


def _verified_fingerprints(cache: Dict[str, dict]) -> set:
    """Return the fingerprints that the cache has as verified."""
    return {entry.get("fingerprint") for entry in cache.values() if entry.get("status") == "verified"}


def _load_cache(cache_path: Path) -> Dict[str, dict]:
    """Load the verification cache JSON, returning {} if it is missing or unreadable."""
    if not cache_path.exists():
        return {}
    try:
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_cache(cache_path: Path, updates: Dict[str, dict]) -> None:
    """Write ``updates`` to the cache on disk, in place of older answers to the same lookups."""
    answered = {entry["fingerprint"] for entry in updates.values()}
    existing = {
        key: entry
        for key, entry in _load_cache(cache_path).items()
        if entry.get("fingerprint") not in answered
    }
    existing.update(updates)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


def parse_report(report_path: Path) -> Dict[str, str]:
    """Return the message for each citation key in a reference-check report.

    Raises:
        ValueError: If the file is not such a report, or not all of one.
    """
    text = report_path.read_text(encoding="utf-8")
    if not text.startswith(REPORT_TITLE + "\n"):
        raise ValueError("not a report of check references")
    rows = re.findall(r"^  \[(.+?)\] (.*)$", text, re.M)
    counts = re.search(r"^Verified: \d+, Not found: (\d+), Author mismatch: (\d+), Error: (\d+)", text, re.M)
    if not counts or len(rows) < sum(map(int, counts.groups())):
        raise ValueError("the report is incomplete")
    return dict(rows)


def run(
    bib_paths: List[Path],
    *,
    output_path: Optional[Path] = None,
    limit: Optional[int] = None,
    console: Optional[Any] = None,
    cache_path: Optional[Path] = None,
    skip_verified: bool = False,
    thorough: bool = False,
    only_keys: Optional[List[str]] = None,
    must_exist: Collection[str] = (),
) -> Tuple[bool, int, List[dict], int]:
    """
    Load .bib files, validate refs against academic DBs, optionally write report.

    cache_path: if set, read/write verification cache (key -> {status, source, date, fingerprint}).
    skip_verified: only validate refs that the cache does not have as verified with the same
        title, authors, DOI and arXiv ID (ignored if thorough).
    thorough: revalidate all refs and ignore cache for filtering.
    only_keys: if set, validate only these citation keys (e.g. from a previous report).
    must_exist: those of ``only_keys`` that are an error if they have no entry.

    Returns:
        (passed, elapsed_ms, issues, ref_count)
        issues: list of dicts with file, line, code, message, severity for ValidationIssue.
    """
    if bibtexparser is None or Reference is None or Validator is None:
        return (
            False,
            0,
            [
                {
                    "file": "(reference_check)",
                    "line": 0,
                    "code": "references",
                    "message": "Missing deps: pip install hallucinator bibtexparser (or pip install -e \".[reference-check]\")",
                    "severity": "error",
                }
            ],
            0,
        )

    t0 = time.time()
    all_refs: List[Tuple[str, Any]] = []
    for p in bib_paths:
        if not p.exists():
            return (
                False,
                int((time.time() - t0) * 1000),
                [{"file": str(p), "line": 0, "code": "references", "message": f"Not found: {p}", "severity": "error"}],
                0,
            )
        all_refs.extend(_bib_entries_to_references(p))

    issues: List[dict] = []
    in_bib = {key for key, _ in all_refs}
    all_refs = [(key, ref) for key, ref in all_refs if ref is not None]
    if only_keys is not None:
        can_look_up = {key for key, _ in all_refs}
        for key in sorted(set(only_keys) - can_look_up):
            message = f"title has fewer than {MIN_TITLE_WORDS} words" if key in in_bib else NO_ENTRY
            if console:
                console.print(f"[yellow]Not checked, {message}: {key}[/yellow]")
            if key in in_bib or key in must_exist:
                issues.append({"file": key, "line": 0, "code": "references", "message": message, "severity": "error"})
        all_refs = [(k, r) for k, r in all_refs if k in only_keys]
    elif not all_refs:  # nothing was checked, so there is no report either
        message = f"no entry has a title of {MIN_TITLE_WORDS} words or more to look up"
        files = ", ".join(map(str, bib_paths))
        issues.append({"file": files, "line": 0, "code": "references", "message": message, "severity": "error"})
        return False, int((time.time() - t0) * 1000), issues, 0

    if skip_verified and not thorough and cache_path:
        verified_before = _verified_fingerprints(_load_cache(cache_path))
        all_refs = [(k, r) for k, r in all_refs if _fingerprint(r) not in verified_before]

    chosen = all_refs
    all_refs = _dedupe_refs(all_refs)
    if limit is not None:  # after the verified ones are gone, so each run checks new ones
        all_refs = all_refs[:limit]

    refs = [r for _, r in all_refs]
    keys = [k for k, _ in all_refs]
    n = len(refs)

    if console and n:
        if only_keys is not None:
            console.print(f"Validating {n} references (only keys with issues from report/file)...")
        else:
            console.print(f"Validating {n} references against academic databases...")
        if skip_verified and not thorough and cache_path:
            console.print("(Skipping refs already marked verified in cache)\n")
        if os.environ.get("OPENALEX_KEY") or os.environ.get("S2_API_KEY"):
            console.print("(Using OPENALEX_KEY / S2_API_KEY for better coverage)\n")
        else:
            console.print("(Optional: OPENALEX_KEY, S2_API_KEY for better coverage)\n")

    results = _validate_resilient(keys, refs, console)
    # The answer for an entry is also the answer for its twins.
    answers = {_fingerprint(ref): result for ref, result in zip(refs, results)}
    chosen = [(key, ref) for key, ref in chosen if _fingerprint(ref) in answers]
    keys, refs = [key for key, _ in chosen], [ref for _, ref in chosen]
    results = [answers[_fingerprint(ref)] for ref in refs]
    n = len(refs)
    elapsed_ms = int((time.time() - t0) * 1000)
    verified = sum(1 for r in results if r.status == "verified")
    not_found = sum(1 for r in results if r.status == "not_found")
    mismatch = sum(1 for r in results if r.status == "author_mismatch")
    errors = sum(1 for r in results if r.status == "error")

    for key, r in zip(keys, results):
        if r.status == "not_found":
            issues.append({"file": key, "line": 0, "code": "references", "message": r.title, "severity": "error"})
        elif r.status == "author_mismatch":
            issues.append({"file": key, "line": 0, "code": "references", "message": f"author_mismatch: {r.title}", "severity": "error"})
        elif r.status == "error":
            issues.append({"file": key, "line": 0, "code": "references", "message": f"error: {r.title}", "severity": "error"})

    if console:
        console.print("")
        console.print("Summary")
        console.print("-------")
        console.print(f"  Verified:        {verified}")
        console.print(f"  Not found:       {not_found}")
        console.print(f"  Author mismatch: {mismatch}")
        if errors:
            console.print(f"  Error (skipped): {errors}")
        console.print(f"  Total:           {n}")
        not_verified = [(k, r) for k, r in zip(keys, results) if r.status in ("not_found", "author_mismatch", "error")]
        if not_verified:
            console.print("")
            console.print("Not verified (review these)")
            console.print("---------------------------")
            for key, r in not_verified:
                title = (r.title or "")[:72] + ("..." if len((r.title or "")) > 72 else "")
                console.print(f"  [{key}]  {r.status}: {title}")

    if output_path is not None:
        output_path = Path(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(REPORT_TITLE + "\n")
            f.write("====================================\n\n")
            f.write(f"Sources: {[str(p) for p in bib_paths]}\n\n")
            f.write(f"Verified: {verified}, Not found: {not_found}, Author mismatch: {mismatch}, Error: {errors}, Total: {n}\n\n")
            f.write("Not found (potential typos or non-indexed):\n")
            for key, r in zip(keys, results):
                if r.status == "not_found":
                    f.write(f"  [{key}] {r.title}\n")
            for issue in issues:
                if issue["file"] not in keys:  # it has no entry to look up
                    f.write(f"  [{issue['file']}] {issue['message']}\n")
            f.write("\nAuthor mismatch:\n")
            for key, r in zip(keys, results):
                if r.status == "author_mismatch":
                    f.write(f"  [{key}] {r.title}\n")
            err_list = [(k, r) for k, r in zip(keys, results) if r.status == "error"]
            if err_list:
                f.write("\nError (validator crash or timeout):\n")
                for key, r in err_list:
                    f.write(f"  [{key}] {r.title}\n")
        # Companion file: one search link per not_verified entry (search online to fix .bib)
        not_verified = [(k, r) for k, r in zip(keys, results) if r.status in ("not_found", "author_mismatch", "error")]
        if not_verified:
            search_links_path = output_path.with_suffix(output_path.suffix + ".search-links.txt")
            with open(search_links_path, "w", encoding="utf-8") as sl:
                sl.write("# key\ttitle\tGoogle Scholar search URL (search online, then update .bib with DOI/arXiv or authors)\n")
                for key, r in zip(keys, results):
                    if r.status in ("not_found", "author_mismatch", "error"):
                        title = (r.title or "").strip()
                        q = quote_plus(title)
                        url = f"https://scholar.google.com/scholar?q={q}"
                        sl.write(f"{key}\t{title}\t{url}\n")
            if console:
                console.print(f"Search links written to {search_links_path} (open each URL to search online, then update .bib)")
        if console:
            console.print(f"\nReport written to {output_path}")

    if cache_path is not None and results:
        now = datetime.now(timezone.utc).isoformat()
        updates = {
            key: {
                "status": r.status,
                "source": r.source or "",
                "date": now,
                "fingerprint": _fingerprint(ref),
            }
            for key, ref, r in zip(keys, refs, results)
        }
        _save_cache(Path(cache_path), updates)

    return not issues, elapsed_ms, issues, n


def check_references(
    repo_root: Path, options: Mapping[str, Any], console: Any
) -> ValidationRunResult:
    """Look up the bibliography as the ``--refs-...`` options of ``binder check`` ask."""

    def path_of(option: str) -> Optional[Path]:
        return repo_root / options[option] if options.get(option) else None  # keeps absolute paths

    limit = options.get("refs_limit")
    if limit is not None and limit < 1:
        return _result([ValidationIssue("--limit", 0, "references", "must be 1 or more")])
    report, keys_file = path_of("refs_only_from_report"), path_of("refs_only_keys_file")
    chosen = report or keys_file
    only_keys: Optional[List[str]] = None
    must_exist: List[str] = []
    if chosen and not chosen.is_file():
        message = f"{'Report' if report else 'Keys file'} not found: {chosen}"
        console.print(f"[red]{message}[/red]")
        return _result([ValidationIssue(str(chosen), 0, "references", message)])
    if report:
        try:
            reported = parse_report(report)
        except ValueError as error:
            return _result([ValidationIssue(str(report), 0, "references", str(error))])
        only_keys = list(reported)
        # An entry may have been removed since, which settles it, unless it was never there.
        must_exist = [key for key, message in reported.items() if message == NO_ENTRY]
    elif keys_file:
        lines = keys_file.read_text(encoding="utf-8").splitlines()
        only_keys = [line.strip() for line in lines if line.strip()]
        if not only_keys:
            return _result([ValidationIssue(str(keys_file), 0, "references", "has no keys")])
        must_exist = only_keys

    output = options.get("refs_output")
    _, elapsed_ms, found, files_checked = run(
        [repo_root / path for path in options.get("refs_file") or DEFAULT_BIB_REL_PATHS],
        output_path=Path(output) if output else None,
        limit=limit,
        console=console,
        cache_path=path_of("refs_cache") or repo_root / ".references_verified.json",
        skip_verified=options.get("refs_skip_verified", False),
        thorough=options.get("refs_thorough", False),
        only_keys=only_keys,
        must_exist=must_exist,
    )
    issues = [
        ValidationIssue(
            file=issue["file"],
            line=issue["line"],
            code=issue["code"],
            message=issue["message"],
            severity=issue.get("severity", "error"),
        )
        for issue in found
    ]
    return _result(issues, files_checked, elapsed_ms)


def _result(
    issues: List[ValidationIssue], files_checked: int = 0, elapsed_ms: int = 0
) -> ValidationRunResult:
    """Describe a finished lookup."""
    return ValidationRunResult(
        name="references",
        description="Bibliography vs academic DBs (hallucinator)",
        files_checked=files_checked,
        issues=issues,
        elapsed_ms=elapsed_ms,
    )
