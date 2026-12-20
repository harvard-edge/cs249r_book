"""Bibliography validation checks extracted from ``ValidateCommand``.

Covers the ``bib`` check group: integrity, orphans, hygiene, style,
key-content, key-year, duplicate-keys, links, and verify, along with their
book-scope resolution and citation-occurrence helpers.
"""

from __future__ import annotations

import hashlib
import json
import re
import ssl
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from ..core.validation_types import ValidationIssue, ValidationRunResult
except ImportError:
    try:
        from core.validation_types import ValidationIssue, ValidationRunResult
    except ImportError:
        try:
            from cli.core.validation_types import ValidationIssue, ValidationRunResult
        except ImportError:
            from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult

try:
    from ..core.project_config import default_repo_root, resolve_bib_path, resolve_rule_path
except ImportError:
    try:
        from core.project_config import default_repo_root, resolve_bib_path, resolve_rule_path
    except ImportError:
        try:
            from cli.core.project_config import default_repo_root, resolve_bib_path, resolve_rule_path
        except ImportError:
            from binder.cli.core.project_config import default_repo_root, resolve_bib_path, resolve_rule_path


@dataclass(frozen=True)
class BibEntryRef:
    """Location and entry type of one bibliography entry."""
    key: str
    path: Path
    line: int
    entry_type: str


@dataclass(frozen=True)
class CitationOccurrence:
    """One citation key found in a QMD line, with context and bibliography scope."""
    key: str
    path: Path
    line: int
    context: str
    scope: Any


_BIB_CITE_RE = re.compile(r"(?<![=,(])\[?@([A-Za-z][\w:.-]*)\b")
_BIB_ENTRY_RE = re.compile(r"^@(?P<entry_type>\w+)\s*\{\s*(?P<key>[\w:.-]+)\s*,", re.M)
_BIB_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_BIB_SINGLE_LETTER_RE = re.compile(r"^[A-Z](\.[A-Z])*$")
_BIB_NON_CITE_PREFIXES = (
    "sec-", "fig-", "tbl-", "eq-", "lst-", "exr-", "exm-", "thm-",
    "cor-", "cnj-", "def-", "prp-", "rem-", "prf-", "alg-", "algo-",
    "ch-", "nb-",
)
_BIB_FALSE_POSITIVE_KEYS = {
    "media", "keyframes", "import", "supports", "page", "font-face",
    "charset", "namespace", "document",
    "grad", "staticmethod", "classmethod", "property", "abstractmethod",
    "dataclass", "cached_property", "wraps",
    "eecs",
}


def _import_bib_lint():
    try:
        from cli.checks import bib_lint
        return bib_lint
    except ImportError:
        try:
            from . import bib_lint
            return bib_lint
        except ImportError:
            try:
                from checks import bib_lint
                return bib_lint
            except ImportError:
                from binder.cli.checks import bib_lint
                return bib_lint


def _import_discover_volumes():
    try:
        from ..core.discovery import discover_volumes
        return discover_volumes
    except ImportError:
        try:
            from core.discovery import discover_volumes
            return discover_volumes
        except ImportError:
            try:
                from cli.core.discovery import discover_volumes
                return discover_volumes
            except ImportError:
                from binder.cli.core.discovery import discover_volumes
                return discover_volumes


def book_bib_scopes(vc: Any) -> List[Any]:
    """Return the bibliography scopes for the book.

    Each discovered volume maps ``<vol>/`` to ``references-<vol>.bib`` when that file exists,
    else to the shared ``references.bib``; front matter and back matter use the shared file.
    """
    cached = getattr(vc, "_bib_scopes_cache", None)
    if cached is not None:
        return cached
    contents = vc.config_manager.book_dir
    shared_bib = resolve_bib_path("master", vc.config_manager.root_dir)
    if not shared_bib.exists():
        shared_bib = contents / "references.bib"
    discover_volumes = _import_discover_volumes()
    scopes: List[Any] = []
    for vol in discover_volumes(contents):
        vol_bib = contents / f"references-{vol}.bib"
        bibs = (vol_bib,) if vol_bib.exists() else (shared_bib,)
        scopes.append(vc._BibScope(vol, (f"{vol}/",), bibs))
    scopes.append(
        vc._BibScope(
            "book-shared",
            ("frontmatter/", "backmatter/"),
            (shared_bib,),
        )
    )
    if getattr(vc, "_text_cache", None) is not None:
        vc._bib_scopes_cache = scopes
    return scopes


def book_bib_scope_for_qmd(vc: Any, qmd_path: Path) -> Optional[Any]:
    """Return the bibliography scope covering a QMD file in the book, or None."""
    try:
        rel = qmd_path.relative_to(vc.config_manager.book_dir).as_posix()
    except ValueError:
        return None
    for scope in book_bib_scopes(vc):
        if any(rel.startswith(prefix) for prefix in scope.qmd_prefixes):
            return scope
    return None


def book_qmd_files_for_bib_root(vc: Any, root: Path) -> List[Path]:
    """Return book QMD files relevant to a bibliography check."""
    contents = vc.config_manager.book_dir
    if root.is_file() and root.suffix == ".qmd":
        return [root] if vc._book_bib_scope_for_qmd(root) is not None else []

    if root.is_file() and root.suffix == ".bib":
        resolved = root.resolve()
        matched_scopes = [
            scope for scope in book_bib_scopes(vc)
            if any(path.resolve() == resolved for path in scope.bib_paths)
        ]
        if not matched_scopes:
            return []
        prefixes = tuple(sorted({prefix for scope in matched_scopes for prefix in scope.qmd_prefixes}))
        files: List[Path] = []
        for prefix in prefixes:
            rel_dir = prefix.removeprefix("contents/").rstrip("/")
            qroot = contents / rel_dir
            if qroot.exists():
                files.extend(vc._qmd_files(qroot))
        return sorted({f for f in files if vc._book_bib_scope_for_qmd(f) is not None})

    if root.exists():
        files = vc._qmd_files(root)
        return [f for f in files if vc._book_bib_scope_for_qmd(f) is not None]

    return []


def book_bib_files_for_root(vc: Any, root: Path) -> List[Path]:
    """Return the existing ``.bib`` files serving the QMD files under a root.

    A ``.bib`` root returns itself. When no scoped QMD files are found, scope bibliographies
    located at or under the root are returned instead.
    """
    if root.is_file() and root.suffix == ".bib":
        return [root]

    selected: Set[Path] = set()
    for qmd in book_qmd_files_for_bib_root(vc, root):
        scope = vc._book_bib_scope_for_qmd(qmd)
        if scope is not None:
            selected.update(path for path in scope.bib_paths if path.exists())
    if selected:
        return sorted(selected)

    bibs: Set[Path] = set()
    for scope in book_bib_scopes(vc):
        for bib in scope.bib_paths:
            if not bib.exists():
                continue
            try:
                if bib == root or bib.is_relative_to(root):
                    bibs.add(bib)
            except ValueError:
                continue
    return sorted(bibs)


def bib_should_skip_cite_key(key: str) -> bool:
    """True when an ``@`` token is not a bibliography citation.

    Skips empty keys, cross-reference and other non-citation prefixes, known CSS and decorator
    false positives, capital initials, and numeric tokens.
    """
    key = key.rstrip(".,;:)")
    return (
        not key
        or key.lower().startswith(_BIB_NON_CITE_PREFIXES)
        or key in _BIB_FALSE_POSITIVE_KEYS
        or bool(_BIB_SINGLE_LETTER_RE.match(key))
        or bool(re.match(r"^\d+\.\d+", key))
    )


def strip_bib_inline_protected(line: str) -> str:
    """Remove inline code, one-line HTML comments, and math before citation scanning."""
    line = re.sub(r"`[^`]*`", "", line)
    line = re.sub(r"<!--.*?-->", "", line)
    # Strip math. Pandoc's `@` citation syntax has no meaning inside math
    # mode, so `$\text{pass@k}$` is notation, not a citation. The refs
    # citations scope already masks math; bib-integrity must match it.
    line = re.sub(r"\$\$.*?\$\$", "", line)
    line = re.sub(r"(?<!\\)\$[^$\n]+\$", "", line)
    return line


def citation_occurrences_for_qmd(vc: Any, path: Path) -> List[CitationOccurrence]:
    """Return citation-key occurrences in a QMD file that has a bibliography scope.

    YAML front matter, HTML comments, style and script blocks, code fences, display math, and
    inline code and math are skipped. Files outside every scope yield an empty list.
    """
    scope = vc._book_bib_scope_for_qmd(path)
    if scope is None:
        return []

    lines = vc._read_text(path).splitlines()
    occurrences: List[CitationOccurrence] = []
    in_yaml = bool(lines and lines[0].strip() == "---")
    in_fence = False
    in_html_comment = False
    in_raw_block: Optional[str] = None
    in_display_math = False

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()

        if line_no > 1 and in_yaml and stripped == "---":
            in_yaml = False
            continue
        if in_yaml:
            continue

        if in_html_comment:
            if "-->" in line:
                in_html_comment = False
            continue
        if "<!--" in line and "-->" not in line:
            in_html_comment = True
            continue

        if in_raw_block:
            if f"</{in_raw_block}>" in line.lower():
                in_raw_block = None
            continue
        lower = line.lower()
        if "<style" in lower and "</style>" not in lower:
            in_raw_block = "style"
            continue
        if "<script" in lower and "</script>" not in lower:
            in_raw_block = "script"
            continue

        if _BIB_FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        # A multi-line `$$ ... $$` display-math block spans several lines,
        # so the per-line math stripping below cannot see its interior.
        if in_display_math:
            if "$$" in line:
                in_display_math = False
            continue
        if line.count("$$") % 2 == 1:
            in_display_math = True
            line = line.split("$$", 1)[0]

        scan_line = strip_bib_inline_protected(line)
        for match in _BIB_CITE_RE.finditer(scan_line):
            key = match.group(1).rstrip(".,;:)")
            if bib_should_skip_cite_key(key):
                continue
            occurrences.append(CitationOccurrence(
                key=key,
                path=path,
                line=line_no,
                context=line.strip()[:220],
                scope=scope,
            ))
    return occurrences


def parse_bib_entries_for_integrity(vc: Any, bib_path: Path) -> Dict[str, BibEntryRef]:
    """Index a ``.bib`` file's entries by key with line and entry type.

    Later duplicates of a key overwrite earlier ones; an unreadable file yields an empty dict.
    """
    try:
        text = vc._read_text(bib_path)
    except OSError:
        return {}
    entries: Dict[str, BibEntryRef] = {}
    line_no = 1
    prev_pos = 0
    for match in _BIB_ENTRY_RE.finditer(text):
        pos = match.start()
        line_no += text.count("\n", prev_pos, pos)
        prev_pos = pos
        key = match.group("key")
        entries[key] = BibEntryRef(
            key=key,
            path=bib_path,
            line=line_no,
            entry_type=match.group("entry_type").lower(),
        )
    return entries


def book_bib_index(vc: Any) -> Dict[Path, Dict[str, BibEntryRef]]:
    """Parse each existing scope bibliography once into a per-file entry index."""
    index: Dict[Path, Dict[str, BibEntryRef]] = {}
    for scope in book_bib_scopes(vc):
        for bib_path in scope.bib_paths:
            if bib_path.exists() and bib_path not in index:
                index[bib_path] = parse_bib_entries_for_integrity(vc, bib_path)
    return index


def run_bib_integrity(vc: Any, root: Path) -> ValidationRunResult:
    """Validate citation keys against the shared book bibliography."""
    t0 = time.time()
    qmd_files = book_qmd_files_for_bib_root(vc, root)
    bib_index = book_bib_index(vc)
    all_bib_locations: Dict[str, List[BibEntryRef]] = defaultdict(list)
    for entries in bib_index.values():
        for entry in entries.values():
            all_bib_locations[entry.key].append(entry)

    issues: List[ValidationIssue] = []
    for qmd in qmd_files:
        for occ in vc._citation_occurrences_for_qmd(qmd):
            allowed_entries: Dict[str, BibEntryRef] = {}
            for bib_path in occ.scope.bib_paths:
                allowed_entries.update(bib_index.get(bib_path, {}))
            if occ.key in allowed_entries:
                continue

            rel = vc._relative_file(occ.path)
            allowed = ", ".join(vc._relative_file(path) for path in occ.scope.bib_paths)
            elsewhere = all_bib_locations.get(occ.key, [])
            if elsewhere:
                locations = ", ".join(
                    f"{vc._relative_file(entry.path)}:{entry.line}" for entry in elsewhere
                )
                issues.append(ValidationIssue(
                    file=rel,
                    line=occ.line,
                    code="bib_scope_violation",
                    message=(
                        f"Citation @{occ.key} is not in the allowed bibliography "
                        f"for {occ.scope.name}; it exists in {locations}."
                    ),
                    severity="error",
                    context=occ.context,
                    suggestion=(
                        f"Copy the reviewed @{occ.key} entry into {allowed}, "
                        f"or replace @{occ.key} with a source already present in that volume."
                    ),
                ))
            else:
                issues.append(ValidationIssue(
                    file=rel,
                    line=occ.line,
                    code="bib_missing_citation",
                    message=(
                        f"Citation @{occ.key} is missing from the allowed "
                        f"bibliography for {occ.scope.name}: {allowed}."
                    ),
                    severity="error",
                    context=occ.context,
                    suggestion=(
                        f"Add a verified @{occ.key} BibTeX entry to {allowed}, "
                        f"or replace/remove @{occ.key} if the local claim should use a different source."
                    ),
                ))

    return ValidationRunResult(
        name="bib-integrity",
        description="Shared book citation-to-BibTeX integrity",
        files_checked=len(qmd_files),
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_bib_orphans(vc: Any, root: Path) -> ValidationRunResult:
    """Report shared BibTeX entries that no book QMD cites."""
    t0 = time.time()
    selected_bibs = book_bib_files_for_root(vc, root)
    qmd_files = book_qmd_files_for_bib_root(vc, root)
    bib_index = book_bib_index(vc)

    cited_by_bib: Dict[Path, Set[str]] = {bib: set() for bib in selected_bibs}
    for qmd in qmd_files:
        for occ in vc._citation_occurrences_for_qmd(qmd):
            for bib_path in occ.scope.bib_paths:
                if bib_path in cited_by_bib and occ.key in bib_index.get(bib_path, {}):
                    cited_by_bib[bib_path].add(occ.key)

    issues: List[ValidationIssue] = []
    for bib_path in selected_bibs:
        entries = bib_index.get(bib_path, {})
        cited = cited_by_bib.get(bib_path, set())
        for key in sorted(set(entries) - cited):
            entry = entries[key]
            issues.append(ValidationIssue(
                file=vc._relative_file(entry.path),
                line=entry.line,
                code="bib_orphan_entry",
                message=(
                    f"@{entry.entry_type}{{{key}}} is not cited by any "
                    "book QMD file in the shared book scope."
                ),
                severity="warning",
                context=f"@{entry.entry_type}{{{key},",
                suggestion=(
                    f"Remove @{key}, cite it where it supports a local claim, "
                    "or document it in a canonical-background allowlist before publication."
                ),
            ))

    return ValidationRunResult(
        name="bib-orphans",
        description="Unused shared bibliography entries",
        files_checked=len(selected_bibs),
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def bib_baseline_key_path(vc: Any, path: Path) -> str:
    """Return the repo-relative path used by bib_lint baseline files."""
    bib_lint = _import_bib_lint()
    return bib_lint.baseline_file_key(path, vc.config_manager.root_dir)


def bib_style_suggestion(rule: str, key: str) -> str:
    """Return a fix suggestion for a bibliography style rule on one entry.

    Unknown rules fall back to a generic rerun hint.
    """
    suggestions = {
        "author-initials-only": (
            f"Verify @{key}'s published byline and expand given names when "
            "publicly attested; keep initials only when the source itself uses initials."
        ),
        "article-missing-volume": (
            f"Add the journal volume for @{key}, or verify the entry is genuinely "
            "preprint-style and adjust the metadata accordingly."
        ),
        "booktitle-suspect-acronym-only": (
            f"Expand @{key}'s booktitle to the official full venue name plus "
            "the acronym in parentheses when applicable."
        ),
        "publisher-not-canonical": (
            f"Verify @{key}'s publisher against the official venue/source. "
            "Use the canonical publisher name, or update the allow-list only after review."
        ),
        "title-appears-all-caps": (
            f"Convert @{key}'s title to semantic sentence case and brace only "
            "acronyms, mixed-case systems, and proper nouns."
        ),
        "booktitle-appears-all-caps": (
            f"Convert @{key}'s booktitle to the official mixed-case venue name "
            "and include the acronym in parentheses when applicable."
        ),
        "title-suspect-titlecase-function": (
            f"Review @{key}'s title for semantic sentence case. Lowercase ordinary "
            "mid-title function words and brace only terms whose capitalization must survive CSL."
        ),
        "title-trailing-period": f"Remove the trailing period from @{key}'s title field.",
        "pages-single-hyphen": f"Use a BibTeX page range with double hyphen for @{key}, e.g. 123--145.",
        "pages-has-prefix": f"Remove p./pp. from @{key}'s pages field; keep only the bare range.",
        "doi-with-prefix": f"Store @{key}'s DOI as a bare DOI without https://doi.org/.",
        "journal-abbreviated": f"Spell out @{key}'s journal title using the official full name.",
        "forbidden-field": f"Remove or convert the forbidden field on @{key}.",
    }
    return suggestions.get(
        rule,
        f"Fix @{key} ({rule}), then rerun ./binder/binder check bib --json.",
    )


def bib_lint_entries(
    vc: Any, bib_path: Path
) -> Tuple[Optional[List[Tuple[Any, List[Any]]]], Optional[str]]:
    """Parse and validate a .bib file once per ``run()`` for hygiene and style scopes.

    Returns ``(entries_with_violations, parse_error)`` where ``entries_with_violations``
    is a list of ``(entry, violations)`` pairs, or ``(None, None)`` if the file cannot
    be read, or ``(None, error_message)`` if ``parse_bib`` raises ``ValueError``.
    """
    bib_lint = _import_bib_lint()

    cache = getattr(vc, "_bib_lint_cache", None)
    key: Optional[Path] = None
    if cache is not None:
        try:
            key = bib_path.resolve()
        except OSError:
            key = bib_path
        if key in cache:
            return cache[key]

    try:
        text = vc._read_text_cached(bib_path)
    except (OSError, UnicodeDecodeError):
        result: Tuple[Optional[List[Tuple[Any, List[Any]]]], Optional[str]] = (None, None)
        if cache is not None and key is not None:
            cache[key] = result
        return result

    try:
        entries, _ = bib_lint.parse_bib(text)
    except ValueError as exc:
        result = (None, str(exc))
        if cache is not None and key is not None:
            cache[key] = result
        return result

    validated = [(entry, list(bib_lint.validate_entry(entry))) for entry in entries]
    result = (validated, None)
    if cache is not None and key is not None:
        cache[key] = result
    return result


def run_bib_hygiene(vc: Any, root: Path) -> ValidationRunResult:
    """Validate .bib files against §5 Bibliography Hygiene schema.

    Native import of cli.checks.bib_lint — no subprocess. Mirrors the
    original `bib_lint --check` semantics:
    only NEW errors (not in books/config/binder/baselines/bib_lint_baseline.json) block;
    baseline-grandfathered errors are silenced. The compatibility script
    remains callable as a standalone CLI for its --fix / --baseline
    modes.
    """
    bib_lint = _import_bib_lint()

    t0 = time.time()
    bib_files = vc._bib_files(root)
    if not bib_files:
        return ValidationRunResult(
            name="bib-hygiene", description="bib-hygiene",
            files_checked=0, issues=[],
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    # Baseline (file, entry_key, rule) tuples — these errors are grandfathered.
    try:
        baseline = bib_lint.load_baseline()
    except Exception:
        baseline = set()

    issues: List[ValidationIssue] = []
    for bib_path in bib_files:
        validated, parse_err = bib_lint_entries(vc, bib_path)
        if parse_err is not None:
            rel = vc._relative_file(bib_path)
            issues.append(ValidationIssue(
                file=rel, line=0, code="parse-error",
                message=f"PARSE ERROR: {parse_err}", severity="error",
            ))
            continue
        if validated is None:
            continue

        fp_key = bib_baseline_key_path(vc, bib_path)
        rel = vc._relative_file(bib_path)

        for entry, violations in validated:
            for v in violations:
                # Mirror bib_lint.py --check semantics exactly:
                # only NEW errors block the gate; warnings and
                # baseline-grandfathered errors are silent. Run the
                # script directly with --report to see warnings.
                if v.severity != "error":
                    continue
                if (fp_key, v.entry_key, v.rule) in baseline:
                    continue
                issues.append(ValidationIssue(
                    file=rel,
                    line=v.entry_line,
                    code=v.rule,
                    message=f"@{entry.entry_type}{{{v.entry_key}}} — {v.message}",
                    severity="error",
                    context="",
                ))

    return ValidationRunResult(
        name="bib-hygiene", description="bib-hygiene (§5)",
        files_checked=len(bib_files), issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_bib_style(vc: Any, root: Path) -> ValidationRunResult:
    """Fail on new warning/info BibTeX metadata debt.

    This is intentionally separate from `bib hygiene`: hygiene is the hard
    schema/error gate, while style is a ratchet over known metadata debt
    such as suspicious title case, initials-only authors, missing journal
    volumes, acronym-only venues, and non-canonical publisher names.
    """
    bib_lint = _import_bib_lint()

    t0 = time.time()
    bib_files = vc._bib_files(root)
    if not bib_files:
        return ValidationRunResult(
            name="bib-style",
            description="bib-style",
            files_checked=0,
            issues=[],
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    try:
        baseline = bib_lint.load_style_baseline()
    except Exception:
        baseline = set()

    issues: List[ValidationIssue] = []
    style_severities = getattr(bib_lint, "STYLE_BASELINE_SEVERITIES", {"warning", "info"})
    for bib_path in bib_files:
        validated, parse_err = bib_lint_entries(vc, bib_path)
        if parse_err is not None:
            rel = vc._relative_file(bib_path)
            issues.append(ValidationIssue(
                file=rel,
                line=0,
                code="bib_style_parse_error",
                message=f"PARSE ERROR: {parse_err}",
                severity="error",
                suggestion="Fix the BibTeX syntax before checking metadata style.",
            ))
            continue
        if validated is None:
            continue

        fp_key = bib_baseline_key_path(vc, bib_path)
        rel = vc._relative_file(bib_path)
        for entry, violations in validated:
            for v in violations:
                if v.severity not in style_severities:
                    continue
                if (fp_key, v.entry_key, v.rule) in baseline:
                    continue
                issues.append(ValidationIssue(
                    file=rel,
                    line=v.entry_line,
                    code=f"bib_style_{v.rule}",
                    message=(
                        f"New bibliography style issue: @{entry.entry_type}{{{v.entry_key}}} "
                        f"— {v.message}. Current debt is grandfathered in "
                        "books/config/binder/baselines/bib_lint_style_baseline.json; new issues must be fixed "
                        "or explicitly accepted by updating that baseline after review."
                    ),
                    severity="error",
                    context=f"@{entry.entry_type}{{{v.entry_key},",
                    suggestion=bib_style_suggestion(v.rule, v.entry_key),
                ))

    return ValidationRunResult(
        name="bib-style",
        description="BibTeX warning/info metadata style ratchet (§5)",
        files_checked=len(bib_files),
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def load_bib_terms(
    repo_root: Optional[Path] = None,
    *,
    allow_repo_fallback: bool = True,
) -> Tuple[frozenset[str], frozenset[str]]:
    """Load corporate author tokens and standards key prefixes from ``bib_terms.yaml``."""
    root = default_repo_root() if repo_root is None else repo_root
    path = resolve_rule_path(
        root,
        "bib_terms.yaml",
        allow_repo_fallback=allow_repo_fallback,
    )
    if not path.is_file():
        return frozenset(), frozenset()
    try:
        import yaml
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=loader) or {}
    except Exception:
        return frozenset(), frozenset()
    if not isinstance(data, dict):
        return frozenset(), frozenset()
    corporate = frozenset(
        str(tok).strip().lower()
        for tok in (data.get("corporate_author_tokens") or [])
        if str(tok).strip()
    )
    standards = frozenset(
        str(tok).strip().lower()
        for tok in (data.get("standards_key_prefixes") or [])
        if str(tok).strip()
    )
    return corporate, standards


def bib_terms(vc: Any) -> Tuple[frozenset[str], frozenset[str]]:
    """Return ``(corporate_author_tokens, standards_key_prefixes)`` for this project."""
    repo_root = getattr(vc.config_manager, "root_dir", None)
    if repo_root is None or Path(repo_root).resolve() == default_repo_root().resolve():
        if vc._BIB_TERMS_CACHE is None:
            type(vc)._BIB_TERMS_CACHE = vc._load_bib_terms(default_repo_root())
        return vc._BIB_TERMS_CACHE
    return vc._load_bib_terms(Path(repo_root))


def run_bib_key_content(vc: Any, root: Path, errors_only: bool = False) -> ValidationRunResult:
    """Verify bib key surname/year tokens match the entry's actual
    author and year fields. With errors_only=True, emit only the
    year-mismatch ERRORs (skip surname-mismatch WARNINGs) so the
    key-year scope can gate pre-commit without the intentional
    project-name-key warnings blocking every commit.
    """
    def fold(s: str) -> str:
        """Lowercase a string and strip combining diacritics."""
        norm = unicodedata.normalize("NFKD", s.lower())
        return "".join(c for c in norm if not unicodedata.combining(c))

    # Loaded from books/config/binder/rules/bib_terms.yaml.
    CORPORATE_AUTHOR_TOKENS, STANDARDS_KEY_PREFIXES = vc._bib_terms()

    def author_list_surnames(author_field: str) -> List[str]:
        """Return author surnames from a BibTeX author field.

        LaTeX accent commands are removed first, and both ``Last, First`` and ``First Last``
        forms are handled. Returns an empty list when either of the first two surnames is a
        corporate token.
        """
        if not author_field:
            return []
        # Strip common LaTeX accent commands so `H\'ebert` → `Hebert`.
        a = re.sub(r"\\['\"`^~]\{?(\w)\}?", r"\1", author_field)
        a = a.strip().strip("{}").strip()
        authors = re.split(r"\s+and\s+", a)
        surnames: List[str] = []
        for raw in authors:
            ent = raw.strip().strip("{}").strip()
            if not ent:
                continue
            if "," in ent:
                surname = ent.split(",", 1)[0].strip().strip("{}").strip()
            else:
                parts = ent.split()
                surname = parts[-1] if parts else ""
            if surname:
                surnames.append(surname)
        for s in surnames[:2]:
            if fold(s) in CORPORATE_AUTHOR_TOKENS:
                return []
        return surnames

    t0 = time.time()
    bib_files = vc._bib_files(root)
    issues: List[ValidationIssue] = []

    entry_header_re = re.compile(r"^@(\w+)\s*\{\s*([\w:_-]+)\s*,", re.M)
    # Surname-year canonical key: lowercase letters then 4-digit year.
    convention_re = re.compile(r"^([a-z]+)(\d{4})")
    # Tolerates one level of nested braces in field values.
    field_re = re.compile(
        r"\b(\w+)\s*=\s*"
        r"(?:\{((?:[^{}]|\{[^{}]*\})*)\}|\"([^\"]*)\")",
        re.S,
    )

    for bib_path in bib_files:
        try:
            text = vc._read_text_cached(bib_path)
        except (OSError, UnicodeDecodeError):
            continue
        try:
            rel = vc._relative_file(bib_path)
        except ValueError:
            rel = str(bib_path)

        line_no = 1
        prev_pos = 0
        for hm in entry_header_re.finditer(text):
            entry_type = hm.group(1).lower()
            key = hm.group(2)
            pos = hm.start()
            line_no += text.count("\n", prev_pos, pos)
            prev_pos = pos

            # Walk balanced braces from the entry's opening { to its
            # matching }. Skips escaped braces inside field values.
            open_brace = text.find("{", hm.start())
            if open_brace < 0:
                continue
            depth = 0
            i = open_brace
            n = len(text)
            while i < n:
                ch = text[i]
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            body = text[open_brace + 1 : i]

            cm = convention_re.match(key.lower())
            if not cm:
                continue
            key_surname = cm.group(1)
            key_year = cm.group(2)

            # Standards/spec keys are not surname-year keys (the regex
            # mis-reads the standard number as a year). Skip them.
            if key_surname in STANDARDS_KEY_PREFIXES:
                continue

            fields: Dict[str, str] = {}
            for fm in field_re.finditer(body):
                name = fm.group(1).lower()
                value = fm.group(2) if fm.group(2) is not None else fm.group(3)
                fields[name] = (value or "").strip()

            author = fields.get("author", "")
            year_field = fields.get("year", "")

            surnames = author_list_surnames(author)

            if surnames and not errors_only:
                # Bidirectional prefix match: tolerates both
                # `boroumandasplos2018` (key longer than surname,
                # appended venue) AND `hebert2018multicalibration`
                # (key shorter, only catches the prefix of a hyphenated
                # surname). One direction must match for it to count.
                matched = False
                for s in surnames:
                    sa = re.sub(r"[^a-z]", "", fold(s))
                    if sa.startswith(key_surname) or key_surname.startswith(sa):
                        matched = True
                        break
                if not matched:
                    first = surnames[0]
                    issues.append(ValidationIssue(
                        file=rel,
                        line=line_no,
                        code="bib_key_surname_mismatch",
                        message=(
                            f"@{entry_type}{{{key}}} — key surname "
                            f"'{key_surname}' matches no author in this "
                            f"entry (first author: '{first}'). Citing the "
                            f"key in prose renders content that contradicts "
                            f"the key. Either rename the key to match an "
                            f"actual author, or replace the entry body to "
                            f"match the work the key names."
                        ),
                        severity="warning",
                        context=f"@{entry_type}{{{key},",
                        suggestion=(
                            f"Verify @{key}. If the entry body is correct, "
                            "rename the citekey to match an actual author and update all citations; "
                            "if the citekey is correct, replace the entry body with the work the key names."
                        ),
                    ))

            if year_field and year_field != key_year:
                # Tolerate a one-year gap: papers commonly key from
                # the arXiv preprint year (e.g. 2021) but record the
                # conference proceedings year (e.g. 2022) in the year
                # field. Both attributions are correct; the gap is
                # convention drift, not corruption. Larger gaps almost
                # always indicate real key/content mismatch.
                try:
                    gap = abs(int(year_field) - int(key_year))
                except ValueError:
                    gap = 99  # unparsable year → flag
                if gap > 1:
                    issues.append(ValidationIssue(
                        file=rel,
                        line=line_no,
                        code="bib_key_year_mismatch",
                        message=(
                            f"@{entry_type}{{{key}}} — key year {key_year} "
                            f"does not match year field {year_field} "
                            f"(gap of {gap} years). The key suggests a "
                            f"different work than the entry actually "
                            f"describes."
                        ),
                        severity="error",
                        context=f"@{entry_type}{{{key},",
                        suggestion=(
                            f"Verify @{key}. If year={year_field} is correct, "
                            f"rename the citekey so it does not claim {key_year}; "
                            f"if the citekey year {key_year} is correct, update the year field."
                        ),
                    ))

    return ValidationRunResult(
        name="bib-key-content",
        description="Bib key prefix must match author surname + year (§5)",
        files_checked=len(bib_files),
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_bib_key_year(vc: Any, root: Path) -> ValidationRunResult:
    """Errors-only subset of key-content: key year vs entry year (>1yr gap).
    Pre-commit gate for the silent-citation-corruption class; the
    surname-mismatch warnings stay in the opt-in key-content scope."""
    res = vc._run_bib_key_content(root, errors_only=True)
    return ValidationRunResult(
        name="bib-key-year",
        description="Bib key year must match entry year (errors-only gate, §5)",
        files_checked=res.files_checked,
        issues=res.issues,
        elapsed_ms=res.elapsed_ms,
    )


def run_bib_duplicate_keys(vc: Any, root: Path) -> ValidationRunResult:
    """Every citekey must be unique. Two entries sharing a key make every
    `[@key]` citation resolve to whichever entry the parser keeps — silent
    ambiguity that no other check catches (bibtex-tidy only warns)."""
    t0 = time.time()
    bib_files = vc._bib_files(root)
    issues: List[ValidationIssue] = []
    header_re = re.compile(r"^@(\w+)\s*\{\s*([^,\s]+)\s*,", re.M)
    for bib_path in bib_files:
        try:
            text = vc._read_text_cached(bib_path)
        except (OSError, UnicodeDecodeError):
            continue
        try:
            rel = vc._relative_file(bib_path)
        except ValueError:
            rel = str(bib_path)
        seen: Dict[str, int] = {}
        line_no = 1
        prev_pos = 0
        for hm in header_re.finditer(text):
            etype = hm.group(1).lower()
            pos = hm.start()
            line_no += text.count("\n", prev_pos, pos)
            prev_pos = pos
            if etype in ("comment", "string", "preamble"):
                continue
            key = hm.group(2)
            if key in seen:
                issues.append(ValidationIssue(
                    file=rel,
                    line=line_no,
                    code="bib_duplicate_key",
                    message=(
                        f"Duplicate citekey @{key} (first defined at line "
                        f"{seen[key]}). Every [@{key}] citation resolves "
                        f"ambiguously to one of the two entries. Rename one "
                        f"key to be unique and update its citations."
                    ),
                    severity="error",
                    context=f"@{etype}{{{key},",
                    suggestion=(
                        f"Give the second entry a distinct key (e.g. @{key}b "
                        f"or @{key}web) and repoint the prose cites that "
                        f"belong to it."
                    ),
                ))
            else:
                seen[key] = line_no
    return ValidationRunResult(
        name="bib-duplicate-keys",
        description="Every citekey must be unique across the bibliography",
        files_checked=len(bib_files),
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_bib_links(vc: Any, root: Path) -> ValidationRunResult:
    """DOI/URL liveness for the shared bibliography (MIT Press: confirm all
    URLs). Network-bound and opt-in. 404/410/DNS = error (dead locator);
    403/401 = warning (bot-block, ambiguous); 2xx/3xx = pass. DOIs are
    checked via https://doi.org/<doi>."""
    t0 = time.time()
    ua = "MLSysBook-binder-bibcheck/1.0 (mailto:jvijay@gmail.com)"
    ctx = ssl.create_default_context()
    field_re = re.compile(r"\b(doi|url)\s*=\s*\{([^{}]*)\}", re.I)
    header_re = re.compile(r"^@(\w+)\s*\{\s*([^,\s]+)\s*,", re.M)

    def resolve(u):
        """Request a URL with HEAD, falling back to GET; return ``(status, error_name)``.

        HEAD network errors and HEAD responses 400, 401, 403, 404, 405, 410, or 501 are retried
        with GET. A GET network error returns ``(None, exception class name)``.
        """
        for method in ("HEAD", "GET"):
            try:
                r = urllib.request.urlopen(urllib.request.Request(
                    u, method=method, headers={"User-Agent": ua}), timeout=25, context=ctx)
                return r.status, None
            except urllib.error.HTTPError as e:
                # Many servers (and doi.org for some DataCite DOIs, e.g.
                # NIST) answer HEAD with 404/403/405 but GET with 200.
                # Retry GET before trusting a HEAD failure.
                if e.code in (403, 401, 405, 400, 404, 410, 501) and method == "HEAD":
                    continue
                return e.code, None
            except Exception as e:
                if method == "GET":
                    return None, type(e).__name__
        return None, "error"

    # collect (key, line, kind, target_url) for the shared book bib only
    targets = []
    shared = root / "books" / "references.bib"
    bib_files = [shared] if shared.exists() else vc._bib_files(root)
    for bib_path in bib_files:
        try:
            text = vc._read_text_cached(bib_path)
        except (OSError, UnicodeDecodeError):
            continue
        try:
            rel = vc._relative_file(bib_path)
        except ValueError:
            rel = str(bib_path)
        # map each entry's char span to (key, line)
        entries = []
        line_no = 1
        prev_pos = 0
        for m in header_re.finditer(text):
            pos = m.start()
            line_no += text.count("\n", prev_pos, pos)
            prev_pos = pos
            entries.append((m.group(2), line_no, pos))
        for fm in field_re.finditer(text):
            kind = fm.group(1).lower()
            val = fm.group(2).strip()
            if not val:
                continue
            url = ("https://doi.org/" + re.sub(r"^https?://(dx\.)?doi\.org/", "", val, flags=re.I)
                   if kind == "doi" else val)
            pos = fm.start()
            key, line = "?", text[:pos].count("\n") + 1
            for k, ln, st in entries:
                if st <= pos:
                    key, line = k, ln
                else:
                    break
            targets.append((rel, key, line, kind, url))

    issues: List[ValidationIssue] = []

    def check(t):
        """Resolve one locator target and return it with its status and error."""
        rel, key, line, kind, url = t
        st, err = resolve(url)
        return (rel, key, line, kind, url, st, err)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed({ex.submit(check, t): t for t in targets}):
            rel, key, line, kind, url, st, err = fut.result()
            # Only a definitive HTTP 404/410 is "dead" (error). A timeout,
            # DNS failure, 5xx, or 403/401 means "could not confirm" — a
            # warning to check by hand, not proof the locator is dead.
            if st in (404, 410):
                issues.append(ValidationIssue(
                    file=rel, line=line, code="bib_dead_locator",
                    message=(f"@{key} {kind} is dead ({st}): {url[:90]}"),
                    severity="error", context=f"{kind} = {{{url[:70]}}}",
                    suggestion="Replace with a resolving DOI/URL or the canonical source page."))
            elif st in (403, 401):
                issues.append(ValidationIssue(
                    file=rel, line=line, code="bib_locator_forbidden",
                    message=(f"@{key} {kind} returned {st} (bot-block; verify by hand): {url[:80]}"),
                    severity="warning", context=f"{kind} = {{{url[:70]}}}",
                    suggestion="Likely a real page that blocks automated requests; confirm in a browser."))
            elif err is not None or st is None or st >= 500:
                issues.append(ValidationIssue(
                    file=rel, line=line, code="bib_locator_unconfirmed",
                    message=(f"@{key} {kind} could not be confirmed ({err or st}): {url[:80]}"),
                    severity="warning", context=f"{kind} = {{{url[:70]}}}",
                    suggestion="Timeout/DNS/5xx — slow or transient; confirm in a browser."))
    issues.sort(key=lambda i: (i.file, i.line))
    return ValidationRunResult(
        name="bib-links",
        description="DOI/URL liveness (MIT Press: confirm all URLs)",
        files_checked=len(bib_files),
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_bib_verify(vc: Any, root: Path) -> ValidationRunResult:
    """Verify BibTeX entries against the cryptographic ledger and primary databases.

    Reads the verification manifest (review/bib-verification/manifest.json or
    binder/tools/bib_verification_manifest.json). Checks sha256 hash of normalized
    entry text to detect tampering or unverified modifications. If entries
    lack verification or hash has drifted, flags them. For unverified entries
    with DOIs, performs live verification against Crossref / DataCite APIs.
    """
    bib_lint = _import_bib_lint()

    t0 = time.time()
    bib_files = vc._bib_files(root)
    if not bib_files:
        return ValidationRunResult(
            name="bib-verify",
            description="Cryptographic ledger & primary database verification",
            files_checked=0,
            issues=[],
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    # Locate manifest: check configured bibliography manifest path first
    issues: List[ValidationIssue] = []
    ledger_path = resolve_bib_path("manifest", vc.config_manager.root_dir)
    if not ledger_path.exists():
        legacy = vc.config_manager.root_dir / "binder" / "tools" / "bib_verification_manifest.json"
        if legacy.exists():
            ledger_path = legacy
        else:
            fallback = vc.config_manager.root_dir / "review" / "bib-verification" / "manifest.json"
            if fallback.exists():
                ledger_path = fallback

    if not ledger_path.exists():
        issues.append(ValidationIssue(
            file=vc._relative_file(ledger_path),
            line=0,
            code="bib_verify_missing_manifest",
            message="Verification ledger not found. Run `./binder/binder check bib --scope verify` to generate.",
            severity="warning",
            suggestion="Run `./binder/binder check bib --scope verify` to establish the cryptographic manifest.",
        ))
        return ValidationRunResult(
            name="bib-verify",
            description="Cryptographic ledger & primary database verification",
            files_checked=len(bib_files),
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    manifest: dict = {}
    try:
        manifest = json.loads(ledger_path.read_text(encoding="utf-8"))
    except Exception as exc:
        issues.append(ValidationIssue(
            file=vc._relative_file(ledger_path),
            line=0,
            code="bib_verify_corrupted_manifest",
            message=f"Verification ledger could not be read: {exc}",
            severity="error",
            suggestion="Regenerate the manifest using the audit tool.",
        ))
        return ValidationRunResult(
            name="bib-verify",
            description="Cryptographic ledger & primary database verification",
            files_checked=len(bib_files),
            issues=issues,
            elapsed_ms=int((time.time() - t0) * 1000),
        )

    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()

    ua = "MLSysBook-binder-bibcheck/1.0 (mailto:jvijay@gmail.com)"

    def compute_entry_hash(raw_text: str) -> str:
        normalized = re.sub(r"\s+", " ", raw_text.strip())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def check_crossref(clean_doi: str) -> tuple[bool, str]:
        url = f"https://api.crossref.org/works/{urllib.parse.quote(clean_doi)}"
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        try:
            with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8")).get("message", {})
                    title = (data.get("title") or [""])[0]
                    return True, title
        except urllib.error.HTTPError as e:
            return False, f"HTTP {e.code}"
        except Exception as e:
            return False, str(e)
        return False, "Not found"

    def check_datacite(clean_doi: str) -> tuple[bool, str]:
        url = f"https://api.datacite.org/dois/{urllib.parse.quote(clean_doi)}"
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        try:
            with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8")).get("data", {}).get("attributes", {})
                    titles = data.get("titles", [])
                    title = titles[0].get("title", "") if titles else ""
                    return True, title
        except urllib.error.HTTPError as e:
            return False, f"HTTP {e.code}"
        except Exception as e:
            return False, str(e)
        return False, "Not found"

    unverified_doi_entries: list[tuple[str, Any, str]] = []

    for bib_path in bib_files:
        try:
            text = vc._read_text_cached(bib_path)
        except (OSError, UnicodeDecodeError):
            continue
        try:
            entries, _ = bib_lint.parse_bib(text)
        except ValueError as exc:
            rel = vc._relative_file(bib_path)
            issues.append(ValidationIssue(
                file=rel,
                line=0,
                code="bib_verify_parse_error",
                message=f"PARSE ERROR: {exc}",
                severity="error",
            ))
            continue

        rel = vc._relative_file(bib_path)
        for entry in entries:
            current_hash = compute_entry_hash(entry.raw)
            record = manifest.get(entry.key)

            if record is None:
                doi_field = entry.get("doi")
                doi_val = doi_field.value.strip() if doi_field else ""
                if doi_val:
                    unverified_doi_entries.append((rel, entry, doi_val))
                else:
                    issues.append(ValidationIssue(
                        file=rel,
                        line=entry.start_line,
                        code="bib_unverified_entry",
                        message=f"@{entry.entry_type}{{{entry.key}}} has not been verified against canonical sources.",
                        severity="warning",
                        context=f"@{entry.entry_type}{{{entry.key},",
                        suggestion="Verify entry against primary academic sources and record in manifest.",
                    ))
                continue

            status = record.get("status")
            recorded_hash = record.get("entry_hash")
            if status == "invalid":
                issues.append(ValidationIssue(
                    file=rel,
                    line=entry.start_line,
                    code="bib_invalid_entry",
                    message=f"@{entry.entry_type}{{{entry.key}}} is flagged as fabricated or invalid citation.",
                    severity="error",
                    context=f"@{entry.entry_type}{{{entry.key},",
                    suggestion="Remove this invalid citation or replace with an authentic reference.",
                ))
            elif not recorded_hash:
                issues.append(ValidationIssue(
                    file=rel,
                    line=entry.start_line,
                    code="bib_missing_sha",
                    message=f"@{entry.entry_type}{{{entry.key}}} is missing SHA-256 hash in verification manifest.",
                    severity="error",
                    context=f"@{entry.entry_type}{{{entry.key},",
                    suggestion="Run verification audit to record cryptographic SHA-256 hash.",
                ))
            elif recorded_hash != current_hash:
                # Only flag drift if the entry is in the primary file recorded in manifest
                rec_file = record.get("file")
                if not rec_file or rec_file == rel or Path(rec_file).name == bib_path.name:
                    issues.append(ValidationIssue(
                        file=rel,
                        line=entry.start_line,
                        code="bib_verification_drift",
                        message=(
                            f"@{entry.entry_type}{{{entry.key}}} has drifted from verified state "
                            f"(hash mismatch: recorded {recorded_hash[:8]}... vs current {current_hash[:8]}...)."
                        ),
                        severity="warning",
                        context=f"@{entry.entry_type}{{{entry.key},",
                        suggestion="Re-verify modified entry and update manifest with audit tool.",
                    ))
            elif status != "verified":
                issues.append(ValidationIssue(
                    file=rel,
                    line=entry.start_line,
                    code="bib_unverified_status",
                    message=f"@{entry.entry_type}{{{entry.key}}} is marked as '{status}' (must be 'verified').",
                    severity="error",
                    context=f"@{entry.entry_type}{{{entry.key},",
                    suggestion="Authenticate entry against canonical databases and record external evidence.",
                ))
            else:
                details = record.get("details", {})
                source = details.get("source") if isinstance(details, dict) else None
                if not source or source in ("unverified", "no_details"):
                    issues.append(ValidationIssue(
                        file=rel,
                        line=entry.start_line,
                        code="bib_unauthenticated_source",
                        message=f"@{entry.entry_type}{{{entry.key}}} lacks authentic external source evidence in manifest.",
                        severity="error",
                        context=f"@{entry.entry_type}{{{entry.key},",
                        suggestion="Verify entry against external academic database or official registry.",
                    ))

    # Check unverified entries that have DOIs
    if unverified_doi_entries:
        offline = getattr(vc, "_offline", False)
        if offline:
            for rel, entry, raw_doi in unverified_doi_entries:
                clean_doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw_doi, flags=re.I).strip()
                issues.append(ValidationIssue(
                    file=rel,
                    line=entry.start_line,
                    code="bib_unverified_doi_offline",
                    message=f"@{entry.entry_type}{{{entry.key}}} DOI `{clean_doi}` has not been verified in manifest (offline mode active).",
                    severity="warning",
                    context=f"doi = {{{clean_doi}}}",
                    suggestion="Run `./binder/binder check bib --scope verify` without --offline to verify against primary APIs.",
                ))
        else:
            def verify_doi_target(t):
                rel, entry, raw_doi = t
                clean_doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw_doi, flags=re.I).strip()
                if clean_doi.startswith("10.48550/arXiv."):
                    ok, title_or_err = check_datacite(clean_doi)
                else:
                    ok, title_or_err = check_crossref(clean_doi)
                return rel, entry, clean_doi, ok, title_or_err

            with ThreadPoolExecutor(max_workers=6) as ex:
                for fut in as_completed([ex.submit(verify_doi_target, t) for t in unverified_doi_entries]):
                    rel, entry, clean_doi, ok, title_or_err = fut.result()
                    if not ok:
                        issues.append(ValidationIssue(
                            file=rel,
                            line=entry.start_line,
                            code="bib_unverified_doi",
                            message=f"@{entry.entry_type}{{{entry.key}}} DOI `{clean_doi}` could not be verified via Crossref/DataCite: {title_or_err}",
                            severity="warning",
                            context=f"doi = {{{clean_doi}}}",
                            suggestion="Check DOI correctness or confirm source in browser.",
                        ))

    issues.sort(key=lambda i: (i.file, i.line))
    return ValidationRunResult(
        name="bib-verify",
        description="Cryptographic ledger & primary database verification",
        files_checked=len(bib_files),
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )
