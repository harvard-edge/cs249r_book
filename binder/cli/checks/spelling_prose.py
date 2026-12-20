"""
Spell check prose content in QMD files using aspell.

Intelligently parses QMD file structure to only check actual prose text,
excluding YAML frontmatter, code blocks, TikZ diagrams, inline code, URLs, etc.
"""
from __future__ import annotations

from functools import lru_cache
import re
import subprocess
from pathlib import Path
from typing import AbstractSet, List, Optional, Tuple


def extract_yaml_frontmatter(content: str) -> Tuple[int, int]:
    """Return the character range of the leading YAML frontmatter.

    The range starts at 0 and ends just past the newline after the closing
    ``---``. Returns ``(0, 0)`` when the content has no closed frontmatter.
    """
    if not content.startswith('---'):
        return (0, 0)
    lines = content.split('\n')
    for i, line in enumerate(lines[1:], 1):
        if line.strip() == '---':
            start = 0
            end = sum(len(lines[j]) + 1 for j in range(i + 1))
            return (start, end)
    return (0, 0)


def extract_code_blocks(content: str) -> List[Tuple[int, int]]:
    """Return character spans of fenced code blocks and ``tikzpicture`` environments."""
    blocks = []
    pattern = r'```.*?```'
    for match in re.finditer(pattern, content, re.DOTALL):
        blocks.append((match.start(), match.end()))
    tikz_pattern = r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}'
    for match in re.finditer(tikz_pattern, content, re.DOTALL):
        blocks.append((match.start(), match.end()))
    return blocks


def extract_inline_code(content: str) -> List[Tuple[int, int]]:
    """Return character spans of single-backtick inline code."""
    spans = []
    pattern = r'`[^`]+?`'
    for match in re.finditer(pattern, content):
        spans.append((match.start(), match.end()))
    return spans


def extract_math_blocks(content: str) -> List[Tuple[int, int]]:
    """Return character spans of ``$$...$$`` display math and ``$...$`` inline math."""
    blocks = []
    pattern = r'\$\$.*?\$\$'
    for match in re.finditer(pattern, content, re.DOTALL):
        blocks.append((match.start(), match.end()))
    pattern = r'(?<!\$)\$(?!\$)[^\$]+?\$(?!\$)'
    for match in re.finditer(pattern, content):
        blocks.append((match.start(), match.end()))
    return blocks


def extract_links_and_urls(content: str) -> List[Tuple[int, int]]:
    """Return character spans that are link or reference syntax rather than prose.

    Covers Markdown link targets (the link text stays checkable), bracketed
    citations, ``{#id}`` attributes, ``@prefix-id`` cross-references, and bare
    HTTP(S) URLs.
    """
    spans = []
    pattern = r'\[([^\]]+)\]\([^\)]+\)'
    for match in re.finditer(pattern, content):
        url_start = match.group(0).find('](') + match.start() + 1
        url_end = match.end() - 1
        spans.append((url_start, url_end))
    pattern = r'(\[@[^\]]+\]|\{#[^\}]+\}|@[a-z]+-[a-z0-9-]+)'
    for match in re.finditer(pattern, content):
        spans.append((match.start(), match.end()))
    pattern = r'https?://[^\s\)>]+'
    for match in re.finditer(pattern, content):
        spans.append((match.start(), match.end()))
    return spans


def extract_quarto_syntax(content: str) -> List[Tuple[int, int]]:
    """Return character spans of fenced-div openers (``::: {...}``) and ``{{< ... >}}`` shortcodes."""
    spans = []
    pattern = r':::\s*\{[^\}]+\}'
    for match in re.finditer(pattern, content):
        spans.append((match.start(), match.end()))
    pattern = r'\{\{<.*?>\}\}'
    for match in re.finditer(pattern, content, re.DOTALL):
        spans.append((match.start(), match.end()))
    return spans


def should_exclude_position(pos: int, exclude_ranges: List[Tuple[int, int]]) -> bool:
    """Return True if character offset ``pos`` falls inside any half-open ``[start, end)`` range."""
    for start, end in exclude_ranges:
        if start <= pos < end:
            return True
    return False


def extract_prose_text(content: str) -> List[Tuple[str, int]]:
    """Split a QMD file into prose segments with their 1-based line numbers.

    All non-prose ranges (frontmatter, code, TikZ, math, links, Quarto syntax)
    are merged, and each line is broken into the stripped runs of characters
    outside them. A line whose first character is already inside an excluded
    range is skipped entirely.
    """
    exclude_ranges = []
    yaml_start, yaml_end = extract_yaml_frontmatter(content)
    if yaml_end > 0:
        exclude_ranges.append((yaml_start, yaml_end))

    exclude_ranges.extend(extract_code_blocks(content))
    exclude_ranges.extend(extract_inline_code(content))
    exclude_ranges.extend(extract_math_blocks(content))
    exclude_ranges.extend(extract_links_and_urls(content))
    exclude_ranges.extend(extract_quarto_syntax(content))

    exclude_ranges.sort()
    merged = []
    for start, end in exclude_ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    prose_segments = []
    lines = content.split('\n')
    pos = 0

    for line_num, line in enumerate(lines, 1):
        line_start = pos
        if not should_exclude_position(line_start, merged):
            prose_text = ""
            for i, char in enumerate(line):
                char_pos = line_start + i
                if not should_exclude_position(char_pos, merged):
                    prose_text += char
                else:
                    if prose_text.strip():
                        prose_segments.append((prose_text.strip(), line_num))
                        prose_text = ""
            if prose_text.strip():
                prose_segments.append((prose_text.strip(), line_num))
        pos = line_start + len(line) + 1

    return prose_segments


def clean_prose_text(text: str) -> str:
    """Strip Markdown emphasis markers and replace punctuation (except ``'`` and ``-``) with spaces."""
    text = re.sub(r'\*\*([^\*]+)\*\*', r'\1', text)
    text = re.sub(r'\*([^\*]+)\*', r'\1', text)
    text = re.sub(r'_([^_]+)_', r'\1', text)
    text = re.sub(r'~~([^~]+)~~', r'\1', text)
    text = re.sub(r'[#\*_~]', '', text)
    text = re.sub(r'[^\w\s\'-]', ' ', text)
    return text.strip()


def _resolve_rule_path(repo_root: Optional[Path], filename: str, *, allow_repo_fallback: bool = True) -> Path:
    try:
        from ..core.project_config import default_repo_root, resolve_rule_path
    except ImportError:  # pragma: no cover - alternate import layouts
        try:
            from core.project_config import default_repo_root, resolve_rule_path
        except ImportError:
            from binder.cli.core.project_config import default_repo_root, resolve_rule_path
    root = default_repo_root() if repo_root is None else repo_root
    return resolve_rule_path(root, filename, allow_repo_fallback=allow_repo_fallback)


@lru_cache(maxsize=16)
def _load_allowlist_file(resolved_path: Path, _mtime_ns: int, _size: int) -> frozenset[str]:
    try:
        raw_lines = resolved_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return frozenset()
    terms = set()
    for raw in raw_lines:
        entry = raw.split("#", 1)[0].strip().lower()
        if entry:
            terms.add(entry)
    return frozenset(terms)


def load_ignore_terms(
    repo_root: Optional[Path] = None,
    *,
    allow_repo_fallback: bool = True,
) -> frozenset[str]:
    """Load book-specific prose spell-check allowlist from ``books/config/binder/rules/spelling_prose_allowlist.txt``."""
    path = _resolve_rule_path(
        repo_root,
        "spelling_prose_allowlist.txt",
        allow_repo_fallback=allow_repo_fallback,
    ).resolve()
    try:
        st = path.stat()
    except OSError:
        return frozenset()
    return _load_allowlist_file(path, st.st_mtime_ns, st.st_size)


def clear_allowlist_cache() -> None:
    """Clear the cached prose spelling allowlist (useful in tests)."""
    _load_allowlist_file.cache_clear()


def check_with_aspell(text: str, ignore_terms: AbstractSet[str]) -> List[str]:
    """Return words ``aspell list --lang=en`` flags in *text*, minus ``ignore_terms``.

    Matching against ``ignore_terms`` is case-insensitive. Returns an empty
    list if aspell is missing, raises, or exits nonzero.
    """
    try:
        result = subprocess.run(
            ['aspell', 'list', '--lang=en'],
            input=text,
            capture_output=True,
            text=True,
            check=False
        )
        if result.returncode == 0:
            words = [w for w in result.stdout.strip().split('\n') if w]
            return [w for w in words if w.lower() not in ignore_terms]
        return []
    except Exception:
        return []


def check_file(
    filepath: Path,
    ignore_terms: Optional[AbstractSet[str]] = None,
) -> List[dict]:
    """Spell-check every prose segment of one QMD file with aspell.

    Runs one aspell subprocess per segment against the allowlist loaded from
    ``books/config/binder/rules/spelling_prose_allowlist.txt`` (unless
    *ignore_terms* is passed explicitly). Returns an empty list if the file
    cannot be read as UTF-8.

    Returns:
        One dict per segment with misspellings, with keys ``file`` (resolved
        path), ``line``, ``text`` (truncated to 100 characters), and
        ``misspelled``.
    """
    terms = load_ignore_terms() if ignore_terms is None else ignore_terms

    try:
        content = filepath.read_text(encoding='utf-8')
    except Exception:
        return []

    prose_segments = extract_prose_text(content)
    errors = []

    for text, line_num in prose_segments:
        cleaned = clean_prose_text(text)
        if not cleaned:
            continue

        misspelled = check_with_aspell(cleaned, terms)
        if misspelled:
            errors.append({
                'file': filepath.resolve(),
                'line': line_num,
                'text': text[:100] + ('...' if len(text) > 100 else ''),
                'misspelled': misspelled
            })

    return errors
