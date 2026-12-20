#!/usr/bin/env python3
"""MIT Press canonical spelling dictionary (§10.7) — detection + fix.

The MIT Press editorial standard §10.7 fixes the canonical spelling of a long
list of terms (Webster's 11th first spelling). This module enforces the
**unambiguous** subset — terms with a single correct form regardless of
grammatical role — plus the proper-noun **capitalizations**. It is imported by
the `mitpress-spelling-dict` validator scope and the `mitpress-terms` format
target, so the check and the auto-fixer share one source of truth.

Deliberately EXCLUDED (context-sensitive — a naive rule false-positives):
  compute-bound / "is compute bound", memory-bound, open-source / "is open
  source", real-time (adj) / real time (n), round-trip / round trip,
  time-series, break-even, data-center (adj) / data center (n). Only the
  one-word error "datacenter" is flagged; the n/adj choice is left to the
  author.

Every hit carries an exact `replacement`, so output is structured for fixes
("tradeoff → trade-off"). Matching happens on a MASKED copy of each line
(inline code, math, link targets, and Quarto attributes blanked to spaces of
equal length), so positions map 1:1 back onto the original and verbatim code
identifiers like `` `numpy` `` are never rewritten.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import yaml

try:
    from ..core.qmd import iter_qmd_files
except ImportError:
    try:
        from core.qmd import iter_qmd_files
    except ImportError:
        try:
            from binder.cli.core.qmd import iter_qmd_files
        except ImportError:
            import sys as _sys
            _cli_dir = str(Path(__file__).resolve().parents[1])
            if _cli_dir not in _sys.path:
                _sys.path.insert(0, _cli_dir)
            from core.qmd import iter_qmd_files

CODE_FENCE_RE = re.compile(r"^\s*```")

# Glossary entries follow their own lowercase-key convention (§10.14 +
# glossary.md), so the §10.7 spelling dictionary does not apply there.
_SKIP_PATH_PARTS = ("/glossary/",)


def should_skip_file(path) -> bool:
    """Return True for files exempt from the dictionary (glossary sources)."""
    return any(part in str(path).replace("\\", "/") for part in _SKIP_PATH_PARTS)

def load_rules(
    repo_root: Optional[Path] = None,
    *,
    allow_repo_fallback: bool = True,
) -> Tuple[List[Tuple[re.Pattern, str]], List[str], List[Tuple[re.Pattern, str]], List[re.Pattern]]:
    """Load MIT Press §10.7 spelling, proper-noun, and exemption rules from ``mitpress_terms.yaml``."""
    try:
        from ..core.project_config import default_repo_root, resolve_rule_path
    except ImportError:  # pragma: no cover - alternate import layouts
        try:
            from core.project_config import default_repo_root, resolve_rule_path
        except ImportError:
            from binder.cli.core.project_config import default_repo_root, resolve_rule_path

    root = default_repo_root() if repo_root is None else repo_root
    yaml_path = resolve_rule_path(
        root,
        "mitpress_terms.yaml",
        allow_repo_fallback=allow_repo_fallback,
    )
    if not yaml_path.is_file():
        return ([], [], [], [])

    try:
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=loader) or {}
    except Exception:
        return ([], [], [], [])
    if not isinstance(data, dict):
        return ([], [], [], [])

    spelling_terms: List[Tuple[re.Pattern, str]] = []
    for item in data.get("spelling_terms") or []:
        if isinstance(item, dict) and "pattern" in item and "replacement" in item:
            spelling_terms.append((re.compile(str(item["pattern"])), str(item["replacement"])))

    case_terms: List[str] = [
        str(term) for term in (data.get("case_terms") or []) if str(term).strip()
    ]
    case_patterns: List[Tuple[re.Pattern, str]] = [
        (re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE), t) for t in case_terms
    ]

    exempt_patterns: List[re.Pattern] = []
    for item in data.get("exempt_patterns") or []:
        raw_pat = item.get("pattern") if isinstance(item, dict) else item
        if isinstance(raw_pat, str) and raw_pat:
            exempt_patterns.append(re.compile(raw_pat))

    return (spelling_terms, case_terms, case_patterns, exempt_patterns)


SPELLING_TERMS, CASE_TERMS, _CASE_PATTERNS, _EXEMPT_PATTERNS = load_rules()


@dataclass(frozen=True)
class Hit:
    """One non-canonical term: 1-based line, matched text, canonical form, and excerpt."""

    line: int
    match: str
    replacement: str
    context: str


def _mask(line: str) -> str:
    """Blank (with equal-length spaces) spans where a term is verbatim."""
    def blank(m):
        """Return spaces matching the length of the matched span."""
        return " " * len(m.group())
    for exempt_re in _EXEMPT_PATTERNS:
        line = exempt_re.sub(blank, line)
    line = re.sub(r"`[^`]*`", blank, line)            # inline code
    line = re.sub(r"\$\$?[^$]*\$\$?", blank, line)    # math
    line = re.sub(r"\]\([^)]*\)", blank, line)        # link/image targets
    line = re.sub(r"\{[^}]*\}", blank, line)          # Quarto attributes
    line = re.sub(r"@[\w:.\-/]+", blank, line)        # cross-refs @sec-/@fig-/@tbl-…
    line = re.sub(r"\[\^[^\]]*\]", blank, line)       # footnote refs [^fn-…]
    line = re.sub(r"\bfn-[\w-]+", blank, line)        # bare footnote ids (def lines)
    return line


def _spans(masked: str) -> List[Tuple[int, int, str]]:
    """Return deduped (start, end, replacement) edits for one masked line.

    First-match-wins on overlapping spans, so a term that is both a spelling
    fix and a case fix (e.g. a hypothetical overlap) is only edited once.
    """
    raw: List[Tuple[int, int, str]] = []
    for pat, repl in SPELLING_TERMS:
        for m in pat.finditer(masked):
            fix = m.expand(repl) if "\\" in repl else repl
            raw.append((m.start(), m.end(), fix))
    for pat, canon in _CASE_PATTERNS:
        for m in pat.finditer(masked):
            if m.group() != canon:
                raw.append((m.start(), m.end(), canon))
    raw.sort()
    out: List[Tuple[int, int, str]] = []
    last_end = -1
    for s, e, r in raw:
        if s >= last_end:
            out.append((s, e, r))
            last_end = e
    return out


def _iter_text_lines(lines: List[str]):
    """Yield (idx, line) for lines that are prose (skip code fences, YAML, #|)."""
    in_code = False
    in_yaml = False
    for idx, line in enumerate(lines):
        s = line.strip()
        if idx == 0 and s == "---":
            in_yaml = True
            continue
        if in_yaml:
            if s == "---":
                in_yaml = False
            continue
        if CODE_FENCE_RE.match(line):
            in_code = not in_code
            continue
        if in_code or s.startswith("#|"):
            continue
        yield idx, line


def find_in_text(text: str) -> List[Hit]:
    """Return a Hit for every non-canonical spelling or capitalization in prose lines."""
    lines = text.splitlines()
    hits: List[Hit] = []
    for idx, line in _iter_text_lines(lines):
        masked = _mask(line)
        for s, e, repl in _spans(masked):
            hits.append(Hit(idx + 1, line[s:e], repl,
                            line[max(0, s - 20): e + 12].strip()))
    return hits


def fix_text(text: str) -> Tuple[str, int]:
    """Rewrite every flagged term to its canonical form.

    Applies the same edits ``find_in_text`` reports, right to left per line so
    offsets stay valid, and preserves original line endings.

    Returns:
        ``(new_text, n_lines_changed)``; the input is returned unchanged with
        0 when nothing needs fixing.
    """
    lines = text.splitlines(keepends=True)
    raw = [ln.rstrip("\n") for ln in lines]
    eols = [ln[len(r):] for ln, r in zip(lines, raw)]
    changed = 0
    for idx, line in _iter_text_lines(raw):
        edits = _spans(_mask(line))
        if not edits:
            continue
        new = line
        for s, e, r in reversed(edits):  # right-to-left preserves indices
            new = new[:s] + r + new[e:]
        if new != line:
            raw[idx] = new
            changed += 1
    if not changed:
        return text, 0
    return "".join(r + e for r, e in zip(raw, eols)), changed


def audit(paths) -> List[tuple]:
    """Return ``(file, line, match, replacement)`` tuples for QMD files under *paths*.

    Directories are searched recursively; glossary files are skipped.
    """
    out: List[tuple] = []
    for rawp in paths:
        p = Path(rawp)
        files = iter_qmd_files(p)
        for f in files:
            if should_skip_file(f):
                continue
            for h in find_in_text(f.read_text(encoding="utf-8", errors="replace")):
                out.append((str(f), h.line, h.match, h.replacement))
    return out
