"""Index check primitives for `binder check index` scopes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

try:
    from ..core.qmd import iter_qmd_files
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from core.qmd import iter_qmd_files
    except ImportError:
        from binder.cli.core.qmd import iter_qmd_files

INDEX_RE = re.compile(r"\\index\{([^{}]*(?:\{[^{}]*\}[^{}]*)?)\}")
SEEREF_RE = re.compile(r"^([^|]+)\|see(?:also)?\{([^}]+)\}$")

def load_allowlists(
    repo_root: Optional[Path] = None,
    *,
    allow_repo_fallback: bool = True,
) -> tuple[set[str], set[str], set[str]]:
    """Load index anti-pattern allowlists from ``books/config/binder/rules/index_allowlist.yaml``."""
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
        "index_allowlist.yaml",
        allow_repo_fallback=allow_repo_fallback,
    )
    if not yaml_path.is_file():
        return (set(), set(), set())

    try:
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=loader) or {}
    except Exception:
        return (set(), set(), set())
    if not isinstance(data, dict):
        return (set(), set(), set())

    generic_bare = {str(x) for x in (data.get("index_generic_bare") or []) if str(x).strip()}
    lowercase_ok = {str(x) for x in (data.get("index_lowercase_ok") or []) if str(x).strip()}
    parenthetical_ok = {
        str(x) for x in (data.get("index_parenthetical_ok") or []) if str(x).strip()
    }
    return (generic_bare, lowercase_ok, parenthetical_ok)


GENERIC_BARE, LOWERCASE_ALLOWLIST, PARENTHETICAL_ALLOWLIST = load_allowlists()

_SKIP_PATH_PARTS = (
    "/frontmatter/", "/backmatter/", "/parts/", "/glossary/", "/appendix", "_shelved", "/_build/",
)


@dataclass(frozen=True)
class IndexIssue:
    """One index-check finding; corpus-wide findings use file ``(corpus)`` and line 0."""

    file: str
    line: int
    code: str
    message: str
    severity: str = "error"


def _skip_file(path: Path, root: Path) -> bool:
    """Check if a path matches ignored content partitions (frontmatter, appendix, shelved, etc.).

    Args:
        path: File path to test.
        root: Scoping root path.

    Returns:
        True if the file should be skipped from index scanning, False otherwise.
    """
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    s = "/" + rel.lstrip("/")
    return any(part in s for part in _SKIP_PATH_PARTS)


def _rel_path(f: Path, root: Path) -> str:
    """Return a display path relative to root (or to root's directory when root is a file).

    Paths outside that base come back absolute, so a cross-file reference such
    as a duplicate definition in another chapter stays unambiguous.

    Args:
        f: File path.
        root: Scoping root path or file.

    Returns:
        Relative path string, or the full path when f lies outside the base.
    """
    base = root.parent if root.is_file() else root
    try:
        return str(f.relative_to(base))
    except ValueError:
        return str(f)


def _iter_qmd_files(root: Path) -> list[Path]:
    """Iterate over all testable QMD files within root or return root if a single QMD.

    Args:
        root: Target file or directory path.

    Returns:
        Sorted list of resolved QMD file Paths.
    """
    if root.is_file():
        return [root] if root.suffix == ".qmd" and not _skip_file(root, root.parent) else []
    if (root / "books").is_dir():
        contents = root / "books"
    elif root.is_dir():
        contents = root
    else:
        return []
    return [
        p for p in iter_qmd_files(contents)
        if not _skip_file(p, root)
    ]


def _read_text(path: Path, text_cache: dict[Path, str] | None = None) -> str:
    """Read UTF-8 text from *path*, using *text_cache* when provided."""
    if text_cache is not None:
        try:
            key = path.resolve()
        except OSError:
            key = path
        cached = text_cache.get(key)
        if cached is not None:
            return cached
        text = path.read_text(encoding="utf-8", errors="replace")
        text_cache[key] = text
        return text
    return path.read_text(encoding="utf-8", errors="replace")


def _resolve_target_files(root: Path, files: list[Path] | None) -> list[Path]:
    """Return explicit testable QMD files when provided, else discover under *root*."""
    if files is None:
        return _iter_qmd_files(root)
    return sorted(
        dict.fromkeys(
            p for p in files
            if p.is_file() and p.suffix == ".qmd" and not _skip_file(p, root)
        )
    )


def check_anti_patterns(
    root: Path,
    *,
    files: list[Path] | None = None,
    text_cache: dict[Path, str] | None = None,
) -> list[IndexIssue]:
    """Check corpus-level \\index{} anti-patterns from index.md §9.

    Scans for sub-subentries (A!B!C), author-year subentries, generic-bare entries,
    inline-Python markers, unescaped ampersands, leading articles, and unallowlisted
    lowercase or acronym headwords.

    Args:
        root: Target directory or file path to check.
        files: Optional explicit list of QMD files to inspect.
        text_cache: Optional shared mapping of resolved path -> file text.

    Returns:
        List of discovered IndexIssue instances.
    """
    # First (file, line) where each key and each headword appears, so a
    # corpus-level finding can say where to start fixing.
    keys: dict[str, tuple[str, int]] = {}
    for f in _resolve_target_files(root, files):
        rel = _rel_path(f, root)
        text = _read_text(f, text_cache)
        for m in INDEX_RE.finditer(text):
            k = m.group(1)
            if "|" not in k and k not in keys:
                keys[k] = (rel, text.count("\n", 0, m.start()) + 1)

    heads: dict[str, tuple[str, int]] = {}
    for k, where in keys.items():
        h = k.split("!", 1)[0]
        if "@" in h:
            h = h.split("@", 1)[1]
        heads.setdefault(h, where)

    issues: list[IndexIssue] = []

    def _add(code: str, samples: list, label: str, where: dict | None = None) -> None:
        """Append one corpus-level issue previewing up to three samples; skip if empty.

        The issue points at the first sample's location; each previewed sample
        carries its own ``file:line``.
        """
        if not samples:
            return
        where = keys if where is None else where
        samples = sorted(samples)

        def _loc(sample: str) -> tuple[str, int] | None:
            return where.get(sample.split(" / ", 1)[-1])

        preview = "; ".join(
            f"{s} ({loc[0]}:{loc[1]})" if (loc := _loc(s)) else str(s)
            for s in samples[:3]
        )
        extra = f" (+{len(samples) - 3} more)" if len(samples) > 3 else ""
        first = _loc(samples[0]) or ("(corpus)", 0)
        issues.append(IndexIssue(
            file=first[0],
            line=first[1],
            code=code,
            message=f"{label}: {len(samples)} hit(s) — e.g. {preview}{extra}",
        ))

    _add("sub_subentries", [k for k in keys if k.count("!") >= 2], "sub-subentries (A!B!C)")
    _add(
        "author_year",
        [k for k in keys if re.search(r"![A-Z][a-zA-Z]+ [12][0-9]{3}\}?$", k)],
        "author-year subentries",
    )
    _add("et_al", [k for k in keys if re.search(r"et al", k, re.IGNORECASE)], "et al. subentries")
    _add("generic_bare", [k for k in keys if k in GENERIC_BARE], "generic-bare entries")
    _add("inline_python", [k for k in keys if "`{python}" in k], "inline-Python in keys")
    _add(
        "underscore_in_key",
        [k for k in keys if "_" in k and "$" not in k],
        "underscore in keys",
    )
    _add("ampersand_unescaped", [k for k in keys if re.search(r"(?<!\\)&", k)], "unescaped &")
    _add(
        "article_leading",
        [k for k in keys if re.match(r"^(The|A|An) ", k)],
        "article-leading mains",
    )
    plural_dups = [
        f"{h[:-1]} / {h}"
        for h in heads
        if h.endswith("s") and not h.endswith(("ss", "us", "is", "ous"))
        and len(h) > 3 and h[:-1] in heads
    ]
    _add("plural_duplicates", plural_dups, "plural-vs-singular duplicates", heads)
    paren_heads = [
        h for h in heads
        if re.match(r".+\([A-Z][A-Z0-9]*\)$", h) and h not in PARENTHETICAL_ALLOWLIST
    ]
    _add("parenthetical_acronym_heads", paren_heads, "parenthetical-acronym headwords", heads)
    lc_off = [h for h in heads if h and h[0].islower() and h not in LOWERCASE_ALLOWLIST]
    _add("lowercase_off_allowlist", lc_off, "lowercase mains off allowlist", heads)

    return issues


def check_tag_placement(
    root: Path,
    *,
    files: list[Path] | None = None,
    text_cache: dict[Path, str] | None = None,
) -> list[IndexIssue]:
    """Check for forbidden ``\\index{}`` tag placement inside bold spans, inline code, or headings.

    Args:
        root: Target directory or file path to check.
        files: Optional explicit list of QMD files to inspect.
        text_cache: Optional shared mapping of resolved path -> file text.

    Returns:
        List of discovered IndexIssue instances.
    """
    issues: list[IndexIssue] = []
    for f in _resolve_target_files(root, files):
        rel = _rel_path(f, root)
        text = _read_text(f, text_cache)
        in_code_block = False
        for i, line in enumerate(text.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                continue
            if in_code_block or "\\index{" not in line:
                continue
            if stripped.startswith("#") and not stripped.startswith("# │"):
                issues.append(IndexIssue(rel, i, "V4_heading", "\\index{} on heading line"))
                continue
            if stripped.startswith(":::"):
                continue
            for m in re.finditer(r"\*\*\\index\{", line):
                before = line[:m.start()]
                pairs = re.findall(r"\*\*[^*\n]+?\*\*", before)
                consumed_pairs = 0
                search_pos = 0
                for p in pairs:
                    idx = before.find(p, search_pos)
                    if idx >= 0:
                        consumed_pairs += 1
                        search_pos = idx + len(p)
                leftover = before[search_pos:]
                if leftover.count("**") % 2 == 0:
                    issues.append(IndexIssue(rel, i, "V1_inside_opening_bold", "\\index{} inside opening **"))
                    break
            for m in re.finditer(r"\\index\{", line):
                before = line[:m.start()]
                ticks = len(re.findall(r"(?<!`)`(?!`)", before))
                if ticks % 2 == 1:
                    issues.append(IndexIssue(rel, i, "V3_inside_code", "\\index{} inside code span"))
                    break
    return issues


def _find_volume_root(path: Path) -> Optional[Path]:
    """Find the containing volume directory for a path, if any.

    Traverses upward from the given path until a volume root directory
    (e.g., 'vol1', 'vol4', 'tinytorch') is identified.

    Args:
        path: File or directory path.

    Returns:
        Path to containing volume root, or None if outside any volume.
    """
    curr = path.resolve() if path.is_file() else path
    if curr.is_file():
        curr = curr.parent
    while curr and curr != curr.parent:
        if (curr.name.startswith("vol") and curr.name[3:].isdigit()) or curr.name == "tinytorch":
            return curr
        curr = curr.parent
    return None


def check_xref_resolves(
    root: Path,
    *,
    files: list[Path] | None = None,
    text_cache: dict[Path, str] | None = None,
) -> list[IndexIssue]:
    """Verify that every |see and |seealso target resolves to an existing index headword.

    When scanning a single chapter file, target headwords are collected from the
    entire containing volume so cross-chapter index references resolve cleanly
    without false positives.

    Args:
        root: Target directory or file path to check.
        files: Optional explicit list of QMD files whose |see references are checked.
        text_cache: Optional shared mapping of resolved path -> file text.

    Returns:
        List of discovered IndexIssue instances with code "xref_unresolved".
    """
    main_heads: set[str] = set()
    see_refs: list[tuple[str, int, str, str]] = []

    target_root = _find_volume_root(root) or root

    # Build target set across containing volume (or requested root)
    for f in _iter_qmd_files(target_root):
        text = _read_text(f, text_cache)
        for m in INDEX_RE.finditer(text):
            k = m.group(1)
            if not SEEREF_RE.match(k):
                h = k.split("!", 1)[0]
                if "@" in h:
                    h = h.split("@", 1)[1]
                main_heads.add(h)

    # Inspect see / seealso references within requested files (or root)
    for f in _resolve_target_files(root, files):
        rel = _rel_path(f, root)
        text = _read_text(f, text_cache)
        for m in INDEX_RE.finditer(text):
            k = m.group(1)
            sm = SEEREF_RE.match(k)
            if sm:
                line = text.count("\n", 0, m.start()) + 1
                see_refs.append((rel, line, sm.group(1).strip(), sm.group(2).strip()))

    issues: list[IndexIssue] = []
    for rel, line, src, tgt in see_refs:
        if tgt not in main_heads:
            issues.append(IndexIssue(
                rel, line, "xref_unresolved",
                f"'{src}' -> '{tgt}' (target not found)",
            ))
    return issues


def check_makeindex_encap_conflicts(
    root: Path,
    *,
    files: list[Path] | None = None,
    text_cache: dict[Path, str] | None = None,
) -> list[IndexIssue]:
    """Check for terms with both direct \\index{X} and \\index{X|see{Y}} in the same file.

    MakeIndex fails during index collation when a headword receives both page-number
    entries and cross-reference encapsulates within the same collation run.

    Args:
        root: Target directory or file path to check.
        files: Optional explicit list of QMD files to inspect.
        text_cache: Optional shared mapping of resolved path -> file text.

    Returns:
        List of discovered IndexIssue instances with code "makeindex_encap_conflict".
    """
    issues: list[IndexIssue] = []
    for f in _resolve_target_files(root, files):
        rel = _rel_path(f, root)
        lines = _read_text(f, text_cache).splitlines()
        terms: dict[str, int] = {}
        see_terms: dict[str, tuple[int, str]] = {}
        for idx, line in enumerate(lines, 1):
            for m in INDEX_RE.finditer(line):
                k = m.group(1)
                sm = SEEREF_RE.match(k)
                if sm:
                    term, tgt = sm.group(1).strip(), sm.group(2).strip()
                    see_terms[term] = (idx, tgt)
                else:
                    h = k.split("!", 1)[0]
                    if "@" in h:
                        h = h.split("@", 1)[1]
                    terms[h] = idx
        conflicts = set(terms.keys()) & set(see_terms.keys())
        for c in sorted(conflicts):
            issues.append(IndexIssue(
                rel, see_terms[c][0], "makeindex_encap_conflict",
                f"Term '{c}' has direct \\index on line {terms[c]} and '|see' index on line {see_terms[c][0]} (causes makeindex error)",
            ))
    return issues


def check_bold_definitions(
    root: Path,
    *,
    text_cache: dict[Path, str] | None = None,
) -> list[IndexIssue]:
    """Enforce the Iron Law of Bolding from emphasis-bold.md:

    1. Any \\index{Term!definition} in body prose must be immediately preceded
       by a bold term (**Term** or ***Term***).
    2. Any bold term in body prose followed by \\index{} must be a formal
       definition (!definition) or appendix refresher (!appendix refresher).
    3. Each \\index{Term!definition} headword must occur at most once per volume.

    Args:
        root: Target directory or file path to check.
        text_cache: Optional shared mapping of resolved path -> file text.

    Returns:
        List of discovered IndexIssue instances.
    """
    target_root = _find_volume_root(root) or root
    vol_definitions: dict[str, list[tuple[Path, int]]] = {}

    # Pass 1: Collect volume-wide definition sites for uniqueness check
    for f in _iter_qmd_files(target_root):
        text = _read_text(f, text_cache)
        in_code = False
        for idx, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for m in re.finditer(r"\\index\{([^}]+)!definition\}", line):
                term = m.group(1).split("@")[-1].strip()
                if term in vol_definitions:
                    vol_definitions[term].append((f, idx))
                else:
                    vol_definitions[term] = [(f, idx)]

    issues: list[IndexIssue] = []

    # Pass 2: Inspect requested files for bold-definition invariants
    for f in _iter_qmd_files(root):
        rel = _rel_path(f, root)
        text = _read_text(f, text_cache)
        in_code = False
        for idx, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code or not stripped or stripped.startswith("|") or stripped.startswith("#"):
                continue

            # Check 1: \index{Term!definition} must be preceded by bold or triple-bold term
            for m in re.finditer(r"\\index\{([^}]+)!definition\}", line):
                term = m.group(1)
                before = line[:m.start()]
                # Strip preceding chained \index{...} tags and whitespace
                before = re.sub(r"(?:\s*\\index\{[^}]+\})*\s*$", "", before)
                has_bold = bool(re.search(r"(?:\*{2,3}[^*]+\*{2,3}|\])\s*$", before))
                if not has_bold:
                    issues.append(IndexIssue(
                        rel, idx, "def_missing_bold",
                        f"\\index{{{term}!definition}} in body prose not preceded by bold term (**Term** or ***Term***)",
                    ))

            # Check 2: duplicate formal definition within volume
            for m in re.finditer(r"\\index\{([^}]+)!definition\}", line):
                term = m.group(1).split("@")[-1].strip()
                sites = vol_definitions.get(term, [])
                if len(sites) > 1 and sites[0] != (f, idx):
                    first_file = _rel_path(sites[0][0], root)
                    issues.append(IndexIssue(
                        rel, idx, "dup_definition",
                        f"Duplicate formal definition of '{term}' (first defined at {first_file}:{sites[0][1]})",
                    ))

            # Check 3: bold term with index must have !definition or !appendix refresher
            # Exclude captions (: **Title**: or fig-cap="..."), footnote definitions ([^fn]: **Term**:),
            # summary takeaway bullets (* **Takeaway**:), and standard callout labels (**Role**:)
            if (
                not stripped.startswith(":")
                and not stripped.startswith("[^")
                and not re.match(r"^(?:[\*\-\d\.]+\s+)?\*\*([^*]+)\*\*(?:\s*\\index\{[^}]+\})*:", stripped)
                and "fig-cap=" not in line
                and "tbl-cap=" not in line
                and "lst-cap=" not in line
            ):
                for m in re.finditer(r"\*\*([^*]+)\*\*(?:\s*\\index\{([^}]+)\})+", line):
                    bold_word = m.group(1).strip()
                    tags = re.findall(r"\\index\{([^}]+)\}", m.group(0))
                    has_def = any("!definition" in t or "!appendix refresher" in t for t in tags)
                    if not has_def:
                        issues.append(IndexIssue(
                            rel, idx, "bold_index_not_def",
                            f"**{bold_word}** has index tag '\\index{{{tags[0]}}}' without !definition",
                        ))

    return issues
