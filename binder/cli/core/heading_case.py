"""Pure MIT Press §10.3.1 heading-case and callout title-case rules.

Lives in ``cli/core/`` with zero imports from ``topics/`` or
``cli/commands/`` so both ``cli/commands/headings.py`` and
``topics/markup/callout_title_case.py`` share the same sentence-case rules and
exemption predicates without layering inversions.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from binder.cli.core.rule_files import rule_data

# ─── Rule data ───────────────────────────────────────────────────────────────

def _load_rules(
    repo_root: Optional[Path] = None,
    *,
    allow_repo_fallback: bool = True,
) -> Tuple[set[str], set[Tuple[str, str]], set[str], set[str], set[str], set[str], set[str]]:
    """Load heading and callout title case rules from ``books/config/binder/rules/heading_rules.yaml``."""
    from binder.cli.core.project_config import default_repo_root, resolve_rule_path
    root = default_repo_root() if repo_root is None else repo_root
    yaml_path = resolve_rule_path(
        root,
        "heading_rules.yaml",
        allow_repo_fallback=allow_repo_fallback,
    )
    if yaml_path.exists():
        try:
            import yaml
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if isinstance(data, dict):
                acronyms = set(data.get("acronyms_and_proper_nouns") or [])
                compound_names = {tuple(p) for p in (data.get("compound_names") or [])}
                dam_axes = set(data.get("dam_axes") or [])
                concept_terms_lower = set(data.get("concept_terms_lower") or [])
                skip_headings = set(data.get("skip_headings") or [])
                skip_callout_titles = set(data.get("skip_callout_titles") or [])
                skip_titles = set(data.get("skip_titles") or [])
                return (
                    acronyms,
                    compound_names,
                    dam_axes,
                    concept_terms_lower,
                    skip_headings,
                    skip_callout_titles,
                    skip_titles,
                )
        except Exception as exc:
            print(
                f"binder headings: could not load {yaml_path} ({type(exc).__name__}: {exc}); "
                "falling back to empty rule sets",
                file=sys.stderr,
            )

    return (set(), set(), set(), set(), set(), set(), set())


(
    ACRONYMS,
    COMPOUND_NAMES,
    DAM_AXES,
    CONCEPT_TERMS_LOWER,
    SKIP_HEADINGS,
    SKIP_CALLOUT_TITLES,
    SKIP_TITLES,
) = _load_rules()


# ─── Regexes ─────────────────────────────────────────────────────────────────

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)(\s*\{[^}]*\})?\s*$")
TOKEN_RE = re.compile(
    r"""
    (?:[A-Za-zÀ-ÖØ-öø-ɏ\u0370-\u03ff][A-Za-zÀ-ÖØ-öø-ɏ0-9\u0370-\u03ff'·³²]*
       (?:[-/\.–][A-Za-zÀ-ÖØ-öø-ɏ0-9\u0370-\u03ff'·³²]+)*
    )
    | \d+[A-Za-z]*
    | :
    | [^\w\s]
    | \s+
    """,
    re.VERBOSE,
)


# ─── Public API: Violation + find_violations ─────────────────────────────────

@dataclass
class Violation:
    """A single heading-case violation found in a file."""

    path: str
    line: int
    current: str
    expected: str


def find_violations(paths: Iterable[str]) -> List[Violation]:
    """Return all heading-case violations across the given .qmd files.

    Used by ``binder headings check``.
    """
    result: List[Violation] = []
    for path in paths:
        if not os.path.isfile(path):
            continue
        if not path.endswith(".qmd"):
            continue
        for line_no, old_line, new_line in _process_file(path, dry_run=True):
            result.append(Violation(
                path=path, line=line_no, current=old_line, expected=new_line,
            ))
    return result


def apply_fixes(paths: Iterable[str]) -> Tuple[int, int]:
    """Apply heading-case fixes in place. Returns (files_changed, total_changes)."""
    files_changed = 0
    total_changes = 0
    for path in paths:
        if not os.path.isfile(path) or not path.endswith(".qmd"):
            continue
        changes = _process_file(path, dry_run=False)
        if changes:
            files_changed += 1
            total_changes += len(changes)
    return files_changed, total_changes


# ─── Internal: tokenization + case classification ────────────────────────────

def _is_single_letter_shape(w: str) -> bool:
    """Return True for a capital-letter label joined to a lowercase word, such as ``S-curve``."""
    return bool(re.match(r"^[A-Z]-[a-z]", w))


def _is_lowercase_api_dotted(w: str) -> bool:
    """Return True for a lowercase dotted API name, such as ``torch.compile`` or ``nn.Module``."""
    return bool(re.match(r"^[a-z][a-z]*\.", w))


def _is_proper_whole(w: str) -> bool:
    """Strict whole-word proper-noun check (no hyphen-splitting heuristics)."""
    if w in ACRONYMS:
        return True
    # Plural: only for multi-letter acronyms (GPUs→GPU) — avoid "Is"→"I"
    if len(w) >= 3 and w.endswith("s") and w[:-1] in ACRONYMS:
        return True
    if len(w) >= 4 and w.endswith("'s") and w[:-2] in ACRONYMS:
        return True
    if _is_single_letter_shape(w):
        return True
    if _is_lowercase_api_dotted(w):
        return True
    if "/" in w and any(c.isupper() for c in w):
        return True
    # Single capital letter label (Archetype A, Case B, variable N)
    if len(w) == 1 and w.isupper() and w.isalpha():
        return True
    # Digit with letter suffix (70B, 3D, 8B)
    if re.match(r"^\d+[A-Z]+$", w):
        return True
    return False


def _is_proper_generic(w: str) -> bool:
    """CamelCase, all-caps, digit-model patterns."""
    if len(w) >= 2 and w.isupper() and w.isalpha():
        return True
    if re.match(r"^[A-Z][a-z]+[A-Z]", w):
        return True
    if re.match(r"^[A-Z][A-Za-z0-9\-]*\d", w):
        return True
    if any(c in w for c in "·") and any(c.isupper() for c in w):
        return True
    return False


def _is_wordlike(tok: str) -> bool:
    """Return True when a token starts with a Latin or Greek letter."""
    return bool(re.match(r"[A-Za-zÀ-ÖØ-öø-ɏ\u0370-\u03ff]", tok)) and tok != ":"


def _parenthetical_axis(text: str) -> Optional[str]:
    """Return the D\u00b7A\u00b7M axis named in a trailing ``(Axis)`` parenthetical, else None."""
    m = re.search(r"\(([A-Z][a-z]+)\)\s*$", text)
    return m.group(1) if m and m.group(1) in DAM_AXES else None


def _case_hyphenated(w: str, is_start: bool) -> Optional[str]:
    """Apply sentence-case to each part of a hyphenated compound per §10.8."""
    sep = "–" if "–" in w else "-"
    parts = w.split(sep)
    if len(parts) < 2:
        return None
    new_parts: List[str] = []
    for i, p in enumerate(parts):
        if not p:
            new_parts.append(p)
            continue
        preserve = False
        if p in ACRONYMS:
            preserve = True
        elif len(p) >= 3 and p.endswith("s") and p[:-1] in ACRONYMS:
            preserve = True
        elif len(p) >= 2 and p.isupper() and p.isalpha():
            preserve = True
        elif re.match(r"^[A-Z][a-z]+[A-Z]", p):
            preserve = True
        elif re.match(r"^[A-Z][A-Za-z0-9]*\d", p):
            preserve = True
        elif re.match(r"^\d+[A-Za-z]+$", p):
            preserve = True
        elif len(p) == 1 and p.isupper() and p.isalpha():
            preserve = True
        elif re.match(r"^[\u0370-\u03ff]+$", p):
            # Greek letter: preserve original case
            preserve = True
        if preserve:
            new_parts.append(p)
            continue
        if i == 0 and is_start:
            new_parts.append(p[0].upper() + p[1:] if len(p) > 1 else p.upper())
        else:
            new_parts.append(p.lower())
    return sep.join(new_parts)


def _is_legislation_act(words: List[str], idx: int) -> bool:
    """Return True when the word at ``idx`` follows a legislation acronym context.

    Matches a preceding regulator acronym (AI, EU, GDPR, ...) or two
    preceding words that are both known acronyms.
    """
    if idx == 0:
        return False
    prev = words[idx - 1]
    if prev in {"AI", "EU", "US", "UK", "HIPAA", "GDPR", "DMCA", "COPPA", "CCPA", "FERPA", "SOX"}:
        return True
    if idx >= 2 and words[idx - 2] in ACRONYMS and prev in ACRONYMS:
        return True
    return False


def _preprocess_math(text: str) -> str:
    """Replace letter-attached ``$^2$``/``$^3$`` superscripts with Unicode ² and ³."""
    # Normalize "C$^3$"-style LaTeX so the tokenizer treats it as a single word.
    text = re.sub(r"([A-Za-z])\$\^3\$", r"\1³", text)
    text = re.sub(r"([A-Za-z])\$\^2\$", r"\1²", text)
    return text


def _postprocess_math(text: str) -> str:
    """Restore Unicode ³ and ² to ``$^3$`` and ``$^2$`` LaTeX superscripts."""
    text = text.replace("³", "$^3$").replace("²", "$^2$")
    return text


def _find_clause_start(toks: List[str], start_idx: int) -> Optional[int]:
    """Find index of the first word to capitalize in a clause starting at start_idx."""
    i = start_idx
    while i < len(toks):
        t = toks[i]
        if not t.strip() or t in {'"', "'", "“", "”", "`", "‘", "’", "(", "["}:
            i += 1
            continue
        if re.match(r"^\d+$", t):
            j = i + 1
            while j < len(toks) and not toks[j].strip():
                j += 1
            if j < len(toks) and toks[j] in {".", ")", ":"}:
                i = j + 1
                continue
        if _is_wordlike(t):
            return i
        return None
    return None


def _fix_sentence_case(text: str, paren_axis: Optional[str] = None) -> str:
    """Transform a heading text into sentence-case form (H3+ rule)."""
    # Stash math spans so tokenizer doesn't touch chars inside $...$
    math_spans: List[str] = []

    def stash(m):
        """Save a ``$...$`` span and return an indexed placeholder for it."""
        math_spans.append(m.group(0))
        return f"\x00MATHSPAN{len(math_spans) - 1}\x00"

    text = re.sub(r"\$[^$]+\$", stash, text)

    toks = [t for t in TOKEN_RE.findall(text) if t != ""]
    sentence_starts = set()
    first_idx = _find_clause_start(toks, 0)
    if first_idx is not None:
        sentence_starts.add(first_idx)
    for i, t in enumerate(toks):
        if t == ":":
            colon_idx = _find_clause_start(toks, i + 1)
            if colon_idx is not None:
                sentence_starts.add(colon_idx)
    words_only = [(i, t) for i, t in enumerate(toks) if _is_wordlike(t)]
    word_idx_map = {tok_idx: word_i for word_i, (tok_idx, _) in enumerate(words_only)}
    words_only_list = [t for _, t in words_only]

    out: List[str] = []
    prev_word: Optional[str] = None
    for i, t in enumerate(toks):
        if _is_wordlike(t):
            w = t
            is_start = i in sentence_starts
            wi = word_idx_map[i]
            # 1. Whole-word proper noun
            if _is_proper_whole(w):
                out.append(w)
                prev_word = w
                continue
            # 2. Compound product/benchmark name (lookahead or lookbehind)
            next_word = words_only_list[wi + 1] if wi + 1 < len(words_only_list) else None
            if next_word and w[0].isupper() and (w, next_word) in COMPOUND_NAMES:
                out.append(w)
                prev_word = w
                continue
            if prev_word and w[0].isupper() and (prev_word, w) in COMPOUND_NAMES:
                out.append(w)
                prev_word = w
                continue
            # 3. Legislation Act/Law in proper-noun context
            if w in {"Act", "Law", "Rule", "Theorem", "Principle", "Axiom", "Directive", "Regulation"} and wi > 0:
                if prev_word and prev_word.endswith("'s") and prev_word[0].isupper():
                    out.append(w)
                    prev_word = w
                    continue
                if _is_legislation_act(words_only_list, wi):
                    out.append(w)
                    prev_word = w
                    continue
            # 4. Hyphenated compound §10.8
            if ("-" in w or "–" in w) and "/" not in w and "." not in w:
                hres = _case_hyphenated(w, is_start)
                if hres is not None:
                    out.append(hres)
                    prev_word = w
                    continue
            # 5. Generic proper-noun patterns
            if _is_proper_generic(w):
                out.append(w)
                prev_word = w
                continue
            # 6. Sentence start
            if is_start:
                out.append(w[0].upper() + w[1:] if len(w) > 1 else w.upper())
                prev_word = w
                continue
            # 7. D·A·M axis
            if w in DAM_AXES and paren_axis == w:
                out.append(w)
                prev_word = w
                continue
            # 8. Default lowercase
            out.append(w.lower())
            prev_word = w
        else:
            out.append(t)
    result = "".join(out)
    # Restore math spans
    for i, span in enumerate(math_spans):
        result = result.replace(f"\x00MATHSPAN{i}\x00", span)
    return result


def is_exempt_heading(text: str) -> bool:
    """Check if a section heading is exempt from case enforcement."""
    return text == "Purpose" or text in SKIP_HEADINGS or text in SKIP_TITLES


def is_exempt_callout_title(text: str) -> bool:
    """Check if a callout title is exempt from case enforcement."""
    return text in SKIP_CALLOUT_TITLES or text in SKIP_TITLES or text in SKIP_HEADINGS


def transform_sentence_case(text: str, is_callout: bool = False) -> str:
    """Transform heading or callout title text into sentence-case form.

    Handles math spans ($...$, $^2$, $^3$), Greek tokens, parenthetical axes,
    acronyms, compound names, and exemptions. If text is exempt, returns original text.
    """
    if is_callout:
        if is_exempt_callout_title(text):
            return text
        axis = _parenthetical_axis(text)
        return _capitalize_names(_fix_sentence_case(text, axis))

    if is_exempt_heading(text):
        return text

    axis = _parenthetical_axis(text)
    pre_text = _preprocess_math(text)
    new_text_raw = _fix_sentence_case(pre_text, axis)
    return _capitalize_names(_postprocess_math(new_text_raw))


def _capitalize_names(text: str) -> str:
    """Write each of ``named_terms`` as listed: ``The fleet law`` becomes ``The Fleet Law``."""
    for name in rule_data("heading_rules.yaml").get("named_terms") or []:
        text = re.sub(rf"\b{re.escape(name)}\b", name, text, flags=re.IGNORECASE)
    return text


def _strip_ignore(src: str) -> set:
    """Return line numbers (1-indexed) to skip: code fences, HTML comments, YAML front matter."""
    src_no_html = re.sub(
        r"<!--.*?-->", lambda m: "\n" * (m.group(0).count("\n")), src, flags=re.DOTALL,
    )
    lines = src_no_html.split("\n")
    skip = set()
    in_fence = False
    in_yaml = False
    for i, line in enumerate(lines, 1):
        if i == 1 and line.strip() == "---":
            in_yaml = True
            skip.add(i)
            continue
        if in_yaml:
            skip.add(i)
            if line.strip() == "---":
                in_yaml = False
            continue
        if re.match(r"^```", line):
            in_fence = not in_fence
            skip.add(i)
            continue
        if in_fence:
            skip.add(i)
    return skip


def heading_changes(src: str) -> List[Tuple[int, str, str]]:
    """Return (line, old_line, new_line) for each H3+ heading in a page that breaks the rule."""
    skip = _strip_ignore(src)
    lines = src.split("\n")
    changes: List[Tuple[int, str, str]] = []
    for i, line in enumerate(lines, 1):
        if i in skip:
            continue
        m = HEADING_RE.match(line)
        if not m:
            continue
        hashes, text, attrs = m.group(1), m.group(2).strip(), (m.group(3) or "")
        level = len(hashes)
        if level <= 2:
            continue
        if is_exempt_heading(text):
            continue
        new_text = transform_sentence_case(text, is_callout=False)
        if new_text != text:
            new_line = f"{hashes} {new_text}{attrs}"
            changes.append((i, line.rstrip(), new_line))
    return changes


def _process_file(path: str, dry_run: bool = True) -> List[Tuple[int, str, str]]:
    """Return the changes one .qmd file needs, and write them unless ``dry_run`` is set."""
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    changes = heading_changes(src)
    if changes and not dry_run:
        lines = src.split("\n")
        for number, _, new_line in changes:
            lines[number - 1] = new_line
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    return changes


__all__ = [
    "ACRONYMS",
    "COMPOUND_NAMES",
    "CONCEPT_TERMS_LOWER",
    "DAM_AXES",
    "HEADING_RE",
    "SKIP_CALLOUT_TITLES",
    "SKIP_HEADINGS",
    "SKIP_TITLES",
    "TOKEN_RE",
    "Violation",
    "_load_rules",
    "_process_file",
    "_strip_ignore",
    "apply_fixes",
    "find_violations",
    "heading_changes",
    "is_exempt_callout_title",
    "is_exempt_heading",
    "transform_sentence_case",
]
