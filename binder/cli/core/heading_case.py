"""Pure MIT Press §10.3.1 heading-case (H1/H2 headline, H3+ sentence) and callout title-case rules.

Lives in ``cli/core/`` with zero imports from ``topics/`` or
``cli/commands/`` so both ``cli/commands/headings.py`` and
``topics/markup/callout_title_case.py`` share the same case rules, canonical
technical-term casing (from ``terms.yaml``), and exemption predicates without
layering inversions.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from binder.cli.core.project_config import default_repo_root, resolve_rule_path
from binder.cli.core.qmd import container_fenced_line_mask, extract_frontmatter
from binder.cli.core.rule_files import (
    all_heading_proper_tokens,
    lowercase_initial_terms,
    rule_data,
    strict_case_map,
)

# ─── Rule data ───────────────────────────────────────────────────────────────

_DEFAULT_HEADLINE_LOWER: frozenset[str] = frozenset(
    {
        "a", "an", "and", "as", "at", "but", "by", "de", "for", "from", "in",
        "into", "nor", "of", "on", "onto", "or", "over", "per", "the", "to",
        "up", "upon", "v.", "van", "via", "von", "vs", "vs.", "with",
    }
)
_SLASH_UNIT_TOKENS: frozenset[str] = frozenset(
    {
        "pJ/MAC", "tokens/s", "FLOP/s", "TFLOP/s", "GFLOP/s", "PFLOP/s",
        "B/s", "GB/s", "TB/s", "MB/s", "bits/s", "img/s", "req/s", "samples/s",
    }
)
_MATH_VAR_HYPHEN_PREFIXES: frozenset[str] = frozenset({"k", "l", "n", "p", "t"})
# The letter in ``Group A`` is a label, not the article, and ``c. 2025`` means circa.
_LETTER_LABEL_RE = re.compile(
    r"\b(?:Appendix|Archetype|Case|Class|Group|Option|Panel|Phase|Plan|Scenario|Team|Tenant|Type)"
    r" A\b"
)
_CIRCA_RE = re.compile(r"\bc\. (?=\d)")
_VERSION_RE = re.compile(r"^v\d")


@dataclass(frozen=True)
class HeadingRules:
    """Compiled rule bundle from ``heading_rules.yaml`` and ``terms.yaml``."""

    acronyms: frozenset[str]
    strict_map: dict[str, tuple[str, ...]]
    lower_init: frozenset[str]
    compound_names: frozenset[Tuple[str, str]]
    named_terms: tuple[str, ...]
    dam_axes: frozenset[str]
    legislation_acronyms: frozenset[str]
    formal_rule_nouns: frozenset[str]
    headline_lower: frozenset[str]
    skip_headings: frozenset[str]
    skip_callout_titles: frozenset[str]
    skip_titles: frozenset[str]


def _compile_bundle(
    repo_root: Optional[Path] = None,
    *,
    allow_repo_fallback: bool = True,
) -> HeadingRules:
    root = default_repo_root() if repo_root is None else Path(repo_root).resolve()
    h_path = resolve_rule_path(root, "heading_rules.yaml", allow_repo_fallback=allow_repo_fallback)
    t_path = resolve_rule_path(root, "terms.yaml", allow_repo_fallback=allow_repo_fallback)
    if not h_path.is_file() and not t_path.is_file():
        return HeadingRules(
            acronyms=frozenset(),
            strict_map={},
            lower_init=frozenset(),
            compound_names=frozenset(),
            named_terms=(),
            dam_axes=frozenset(),
            legislation_acronyms=frozenset(),
            formal_rule_nouns=frozenset(),
            headline_lower=_DEFAULT_HEADLINE_LOWER,
            skip_headings=frozenset(),
            skip_callout_titles=frozenset(),
            skip_titles=frozenset(),
        )

    hdata = rule_data("heading_rules.yaml", repo_root=root, allow_repo_fallback=allow_repo_fallback)
    acronyms = all_heading_proper_tokens(root, allow_repo_fallback=allow_repo_fallback)
    smap = dict(strict_case_map(root, allow_repo_fallback=allow_repo_fallback))
    lower_init = lowercase_initial_terms(root, allow_repo_fallback=allow_repo_fallback)
    compound_names = frozenset(
        tuple(p) for p in (hdata.get("compound_names") or []) if isinstance(p, list) and len(p) == 2
    )
    named_terms = tuple(str(x) for x in (hdata.get("named_terms") or []))
    dam_axes = frozenset(str(x) for x in (hdata.get("dam_axes") or []))
    leg_raw = hdata.get("legislation_acronyms")
    legislation = (
        frozenset(str(x) for x in leg_raw)
        if isinstance(leg_raw, list)
        else frozenset({"AI", "EU", "US", "UK", "HIPAA", "GDPR", "DMCA", "COPPA", "CCPA", "FERPA", "SOX"})
    )
    nouns_raw = hdata.get("formal_rule_nouns")
    formal_nouns = (
        frozenset(str(x) for x in nouns_raw)
        if isinstance(nouns_raw, list)
        else frozenset({"Act", "Law", "Rule", "Theorem", "Principle", "Axiom", "Directive", "Regulation"})
    )
    hl_raw = hdata.get("headline_lowercase_words")
    headline_lower = (
        frozenset(str(x).lower() for x in hl_raw)
        if isinstance(hl_raw, list) and hl_raw
        else _DEFAULT_HEADLINE_LOWER
    )
    skip_headings = frozenset(str(x) for x in (hdata.get("skip_headings") or []))
    skip_callout_titles = frozenset(str(x) for x in (hdata.get("skip_callout_titles") or []))
    skip_titles = frozenset(str(x) for x in (hdata.get("skip_titles") or []))
    return HeadingRules(
        acronyms=acronyms,
        strict_map=smap,
        lower_init=lower_init,
        compound_names=compound_names,
        named_terms=named_terms,
        dam_axes=dam_axes,
        legislation_acronyms=legislation,
        formal_rule_nouns=formal_nouns,
        headline_lower=headline_lower,
        skip_headings=skip_headings,
        skip_callout_titles=skip_callout_titles,
        skip_titles=skip_titles,
    )


def _load_rules(
    repo_root: Optional[Path] = None,
    *,
    allow_repo_fallback: bool = True,
) -> Tuple[set[str], set[Tuple[str, str]], set[str], set[str], set[str], set[str]]:
    """Load heading and callout title case rule sets (tuple interface for tests)."""
    b = _compile_bundle(repo_root, allow_repo_fallback=allow_repo_fallback)
    return (
        set(b.acronyms),
        set(b.compound_names),
        set(b.dam_axes),
        set(b.skip_headings),
        set(b.skip_callout_titles),
        set(b.skip_titles),
    )


_LAZY_RULE_INDEX = {
    "ACRONYMS": 0,
    "COMPOUND_NAMES": 1,
    "DAM_AXES": 2,
    "SKIP_HEADINGS": 3,
    "SKIP_CALLOUT_TITLES": 4,
    "SKIP_TITLES": 5,
}


def __getattr__(name: str):
    idx = _LAZY_RULE_INDEX.get(name)
    if idx is not None:
        return _load_rules()[idx]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ─── Regexes (total tokenizer: never drops any character) ────────────────────

HEADING_RE = re.compile(
    r"^(#{1,6})\s+(.*?)((?:\s+\{\s*(?:[#.]|[A-Za-z_][\w-]*=)[^}]*\})?(?:\s*<!--.*?--!?>)*)\s*$"
)
_ANGLE_LINK_DEST = r"<(?:[^<>\n\\]|\\.)*>"
_BARE_LINK_DEST = r"(?:[^()\s\\]|\\.|\((?:[^()\s\\]|\\.|\([^()\s]*\))*\))*"
_LINK_TITLE_OPT = (
    r'(?:\s+(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|\((?:[^)\\]|\\.)*\)))?'
)
_LINK_TARGET_PAT = (
    rf"\]\(\s*(?:{_ANGLE_LINK_DEST}|{_BARE_LINK_DEST}){_LINK_TITLE_OPT}\s*\)"
    r"|\]\[[^\]]*\]"
)
_NESTED_TEX_BRACES = r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}"
_HTML_TAG_PAT = r"""</?[A-Za-z](?:[^>"'\n]|"[^"\n]*"|'[^'\n]*')*>"""
_PROTECTED_HEADING_SPAN_RE = re.compile(
    rf"<!--.*?--!?>|(`+)(?!`).*?(?<!`)\1(?!`)|\$[^$]+\$|{_LINK_TARGET_PAT}|<https?://[^>]+>|<[^>\s]+@[^>\s]+>|{_HTML_TAG_PAT}|https?://\S+|\{{\s*(?:[#.]|[A-Za-z_][\w-]*=)[^}}]*\}}|\{{\\[A-Za-z]+\b(?:[^{{}}]|\{{[^{{}}]*\}})*\}}|@[\w:.\-/]+|\[\^[^\]]*\]|\\[A-Za-z]+(?:\[[^\]]*\])?(?:{_NESTED_TEX_BRACES})*"
)
TOKEN_RE = re.compile(
    r"""
    \x00PROTSPAN\d+\x00
    | (?:[A-Za-z]\.){2,}
    | (?:[A-Za-zÀ-ÖØ-öø-ɏ\u00b5\u0370-\u03ff][A-Za-zÀ-ÖØ-öø-ɏ0-9\u00b5\u0370-\u03ff'’·³²]*
         (?:(?:_+|[-/\.–])[A-Za-zÀ-ÖØ-öø-ɏ0-9\u00b5\u0370-\u03ff'’·³²]+)*
      )
    | \d+(?:[-–][A-Za-zÀ-ÖØ-öø-ɏ0-9\u00b5\u0370-\u03ff']+)+
    | \d+[A-Za-z\u00b5\u0370-\u03ff]*
    | [:—]
    | \s+
    | .
    """,
    re.VERBOSE | re.DOTALL,
)


# ─── Public API: Violation + find_violations ─────────────────────────────────


@dataclass
class Violation:
    """A single heading-case violation found in a file."""

    path: str
    line: int
    current: str
    expected: str


def find_violations(paths: Iterable[str], *, for_apply: bool = False) -> List[Violation]:
    """Return all heading-case violations across the given .qmd files."""
    result: List[Violation] = []
    for path in paths:
        if not os.path.isfile(path) or not path.endswith(".qmd"):
            continue
        for line_no, old_line, new_line in _process_file(
            path, dry_run=True, for_apply=for_apply
        ):
            result.append(Violation(path=path, line=line_no, current=old_line, expected=new_line))
    return result


def apply_fixes(paths: Iterable[str]) -> Tuple[int, int]:
    """Apply unambiguous heading-case fixes in place. Returns (files_changed, total_changes)."""
    files_changed = 0
    total_changes = 0
    for path in paths:
        if not os.path.isfile(path) or not path.endswith(".qmd"):
            continue
        changes = _process_file(path, dry_run=False, for_apply=True)
        if changes:
            files_changed += 1
            total_changes += len(changes)
    return files_changed, total_changes


# ─── Internal: tokenization + case classification ────────────────────────────


def _is_single_letter_shape(w: str) -> bool:
    """Return True for a capital-letter label joined to a lowercase word, such as ``S-curve``."""
    return bool(re.match(r"^[A-Z]-[a-z]", w))


def _is_lowercase_api_dotted(w: str) -> bool:
    """Return True for a lowercase dotted API or snake_case identifier (``torch.compile``, ``snake_case``)."""
    return "_" in w or bool(re.match(r"^[a-z][a-z0-9_]*\.", w))


def _is_micro_or_greek_unit(w: str) -> bool:
    """Return True for micro/Greek-prefixed units or symbols such as ``µs``, ``μs``, ``μW``."""
    return bool(re.match(r"^[\u00b5\u0370-\u03ff]", w))


def _is_dotted_initialism(w: str) -> bool:
    """Return True for dotted abbreviations such as ``U.S.`` or ``i.i.d.``."""
    return bool(re.fullmatch(r"(?:[A-Za-z]\.){2,}", w))


def _canonical_strict_token(
    w: str,
    rules: HeadingRules,
    *,
    is_start: bool = False,
    for_apply: bool = False,
) -> Optional[str]:
    """Return canonical spelling from ``terms.yaml`` (strict_case + variant_groups), or None."""
    for apos in ("'s", "’s"):
        if w.lower().endswith(apos):
            base = w[:-2]
            if base.lower() in rules.strict_map:
                allowed = rules.strict_map[base.lower()]
                if base in allowed:
                    return base + w[-2:]
                if len(allowed) > 1:
                    return (base if for_apply else f"<{'|'.join(allowed)}>") + w[-2:]
                chosen = allowed[0]
                if is_start and chosen[0].islower() and base == chosen[0].upper() + chosen[1:]:
                    chosen = base
                return chosen + w[-2:]
    if w.lower() in rules.strict_map:
        allowed = rules.strict_map[w.lower()]
        if w in allowed:
            return w
        if len(allowed) > 1:
            return w if for_apply else f"<{'|'.join(allowed)}>"
        primary = allowed[0]
        if is_start and primary[0].islower() and w == primary[0].upper() + primary[1:]:
            return w
        return primary
    return None


def _is_proper_whole(w: str, rules: HeadingRules) -> bool:
    """Strict whole-word proper-noun check (no hyphen-splitting heuristics)."""
    if _is_lowercase_api_dotted(w) or _is_micro_or_greek_unit(w) or _is_dotted_initialism(w):
        return True
    if w in rules.acronyms:
        return True
    if len(w) >= 3 and w.endswith("s") and w[:-1] in rules.acronyms:
        return True
    for apos in ("'s", "’s"):
        if len(w) >= 4 and w.endswith(apos) and w[:-2] in rules.acronyms:
            return True
    if _is_single_letter_shape(w):
        return True
    if w in rules.lower_init:
        return True
    if "/" in w and any(c.isupper() for c in w):
        return True
    if len(w) == 1 and w.isupper() and w.isalpha():
        return True
    if re.match(r"^\d+[A-Z]+$", w):
        return True
    return False


def _is_proper_generic(w: str) -> bool:
    """CamelCase, all-caps, digit-model patterns (checked only after strict_map)."""
    if len(w) >= 2 and w.isupper() and w.isalpha():
        return True
    if re.match(r"^[A-Z][a-z]+[A-Z]", w):
        return True
    if re.match(r"^[A-Z][A-Za-z0-9\-]*\d", w):
        return True
    if "·" in w and any(c.isupper() for c in w):
        return True
    return False


def _is_wordlike(tok: str) -> bool:
    """Return True when a token starts with a Latin/Greek/underscore character."""
    return (
        not tok.startswith("\x00PROTSPAN")
        and bool(re.match(r"[A-Za-zÀ-ÖØ-öø-ɏ\u00b5\u0370-\u03ff_]", tok))
        and tok not in {":", "—"}
    )


def _is_headline_wordlike(tok: str) -> bool:
    return (
        not tok.startswith("\x00PROTSPAN")
        and bool(re.match(r"[A-Za-zÀ-ÖØ-öø-ɏ\u00b5\u0370-\u03ff0-9_]", tok))
        and tok not in {":", "—"}
    )


def _parenthetical_axis(text: str, rules: HeadingRules) -> Optional[str]:
    """Return the D·A·M axis named in a trailing ``(Axis)`` parenthetical, else None."""
    m = re.search(r"\(([A-Z][a-z]+)\)\s*$", text)
    return m.group(1) if m and m.group(1) in rules.dam_axes else None


def _case_hyphenated(
    w: str,
    is_start: bool,
    rules: HeadingRules,
    *,
    for_apply: bool = False,
) -> Optional[str]:
    """Apply sentence-case to each part of a hyphenated compound per §10.8."""
    sep = "–" if "–" in w else "-"
    parts = w.split(sep)
    if len(parts) < 2:
        return None
    new_parts: List[str] = []
    n_parts = len(parts)
    i = 0
    while i < n_parts:
        if sep == "-":
            matched = False
            for end_i in range(n_parts, i, -1):
                sub = "-".join(parts[i:end_i])
                if not sub:
                    continue
                strict_sub = _canonical_strict_token(
                    sub, rules, is_start=(i == 0 and is_start), for_apply=for_apply
                )
                if strict_sub is not None:
                    new_parts.append(strict_sub)
                    i = end_i
                    matched = True
                    break
            if matched:
                continue
        p = parts[i]
        if not p:
            new_parts.append(p)
            i += 1
            continue
        strict_p = _canonical_strict_token(
            p, rules, is_start=(i == 0 and is_start), for_apply=for_apply
        )
        if strict_p is not None:
            new_parts.append(strict_p)
            i += 1
            continue
        preserve = False
        if _is_micro_or_greek_unit(p) or "_" in p:
            preserve = True
        elif p in rules.acronyms:
            preserve = True
        elif len(p) >= 3 and p.endswith("s") and p[:-1] in rules.acronyms:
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
        if preserve:
            new_parts.append(p)
            i += 1
            continue
        if i == 0 and is_start:
            new_parts.append(p[0].upper() + p[1:] if len(p) > 1 else p.upper())
        else:
            new_parts.append(p.lower())
        i += 1
    return sep.join(new_parts)


def _is_legislation_act(words: List[str], idx: int, rules: HeadingRules) -> bool:
    """Return True when the word at ``idx`` follows a legislation acronym context."""
    if idx == 0:
        return False
    prev = words[idx - 1]
    if prev in rules.legislation_acronyms:
        return True
    if idx >= 2 and words[idx - 2] in rules.acronyms and prev in rules.acronyms:
        return True
    return False


def _preprocess_math(text: str) -> str:
    """Replace letter-attached ``$^2$``/``$^3$`` superscripts with Unicode ² and ³."""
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


def _fix_sentence_case(
    text: str,
    rules: HeadingRules,
    paren_axis: Optional[str] = None,
    *,
    for_apply: bool = False,
) -> str:
    """Transform a heading or callout title text into sentence-case form (H3+ rule)."""
    protected_spans: List[str] = []

    def stash(m: re.Match[str]) -> str:
        protected_spans.append(m.group(0))
        return f"\x00PROTSPAN{len(protected_spans) - 1}\x00"

    text = _PROTECTED_HEADING_SPAN_RE.sub(stash, text)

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
            # 1. Canonical strict technical term or variant group
            strict_w = _canonical_strict_token(
                w, rules, is_start=is_start, for_apply=for_apply
            )
            if strict_w is not None:
                out.append(strict_w)
                prev_word = strict_w
                continue
            # 2. Slash-joined compound with strict sub-tokens
            if "/" in w and w not in _SLASH_UNIT_TOKENS and "_" not in w:
                slash_parts = w.split("/")
                fixed_slash = []
                any_strict = False
                for sp_i, sp in enumerate(slash_parts):
                    sc = _canonical_strict_token(
                        sp, rules, is_start=(is_start and sp_i == 0), for_apply=for_apply
                    )
                    if sc is not None:
                        fixed_slash.append(sc)
                        any_strict = True
                    else:
                        fixed_slash.append(sp)
                if any_strict:
                    joined_slash = "/".join(fixed_slash)
                    out.append(joined_slash)
                    prev_word = joined_slash
                    continue
            # 3. Whole-word proper noun / preserved acronym / snake_case / micro-unit / U.S.
            if _is_proper_whole(w, rules):
                out.append(w)
                prev_word = w
                continue
            # 4. Compound product/benchmark name
            next_word = words_only_list[wi + 1] if wi + 1 < len(words_only_list) else None
            if next_word and w[0].isupper() and (w, next_word) in rules.compound_names:
                out.append(w)
                prev_word = w
                continue
            if prev_word and w[0].isupper() and (prev_word, w) in rules.compound_names:
                out.append(w)
                prev_word = w
                continue
            # 5. Legislation Act/Law in proper-noun context
            if w in rules.formal_rule_nouns and wi > 0:
                if prev_word and (prev_word.endswith("'s") or prev_word.endswith("’s")) and prev_word[0].isupper():
                    out.append(w)
                    prev_word = w
                    continue
                if _is_legislation_act(words_only_list, wi, rules):
                    out.append(w)
                    prev_word = w
                    continue
            # 6. Hyphenated compound §10.8
            if ("-" in w or "–" in w) and "/" not in w and "." not in w and "_" not in w:
                hres = _case_hyphenated(w, is_start, rules, for_apply=for_apply)
                if hres is not None:
                    out.append(hres)
                    prev_word = hres
                    continue
            # 7. Generic proper-noun patterns
            if _is_proper_generic(w):
                out.append(w)
                prev_word = w
                continue
            # 8. Sentence start
            if is_start:
                cased = w[0].upper() + w[1:] if len(w) > 1 else w.upper()
                out.append(cased)
                prev_word = cased
                continue
            # 9. D·A·M axis
            if w in rules.dam_axes and paren_axis == w:
                out.append(w)
                prev_word = w
                continue
            # 10. Default lowercase
            low = w.lower()
            out.append(low)
            prev_word = low
        else:
            out.append(t)
    # Apply named_terms BEFORE restoring protected spans so backtick code is never mutated
    result = _capitalize_names("".join(out), rules)
    for i, span in enumerate(protected_spans):
        result = result.replace(f"\x00PROTSPAN{i}\x00", span)
    return result


def _headline_word(
    w: str,
    is_edge: bool,
    rules: HeadingRules,
    *,
    for_apply: bool = False,
) -> str:
    """Transform a single token into headline-case form (H1/H2 rule)."""
    strict_w = _canonical_strict_token(w, rules, is_start=False, for_apply=for_apply)
    if strict_w is not None:
        return strict_w
    if (
        _is_lowercase_api_dotted(w)
        or _is_micro_or_greek_unit(w)
        or _is_dotted_initialism(w)
        or _VERSION_RE.match(w)
        or w in rules.lower_init
    ):
        return w
    if w in rules.acronyms:
        return w
    for suf in ("s", "'s", "’s"):
        if len(w) >= 2 + len(suf) and w.endswith(suf) and w[: -len(suf)] in rules.acronyms:
            return w
    if "/" in w:
        if w in _SLASH_UNIT_TOKENS:
            return w
        return "/".join(
            _headline_word(p, True, rules, for_apply=for_apply) if p else p
            for p in w.split("/")
        )
    if re.match(r"^\d", w):
        if "-" in w or "–" in w:
            sep = "–" if "–" in w else "-"
            first, rest = w.split(sep, 1)
            return first + sep + _headline_word(rest, True, rules, for_apply=for_apply)
        return w
    if "-" in w or "–" in w:
        sep = "–" if "–" in w else "-"
        parts = w.split(sep)
        n_parts = len(parts)
        if sep == "-":
            # Check if a multi-part registered strict term (e.g. U-Net, BERT-Base, t-SNE) sits inside w
            has_multi_strict = any(
                _canonical_strict_token("-".join(parts[a:b]), rules, is_start=False, for_apply=for_apply)
                is not None
                for a in range(n_parts)
                for b in range(a + 2, n_parts + 1)
            )
        else:
            has_multi_strict = False
        if not has_multi_strict and re.match(r"^[A-Za-z]-[A-Za-z]", w):
            p0, rest = w.split("-", 1)
            if p0.isupper() or p0 in _MATH_VAR_HYPHEN_PREFIXES:
                return p0 + "-" + _headline_word(rest, True, rules, for_apply=for_apply)
            return p0.upper() + "-" + _headline_word(rest, True, rules, for_apply=for_apply)
        out_p: List[str] = []
        idx = 0
        while idx < n_parts:
            if sep == "-":
                matched = False
                for end_idx in range(n_parts, idx, -1):
                    sub = "-".join(parts[idx:end_idx])
                    if not sub:
                        continue
                    cp_sub = _canonical_strict_token(
                        sub, rules, is_start=False, for_apply=for_apply
                    )
                    if cp_sub is not None:
                        out_p.append(cp_sub)
                        idx = end_idx
                        matched = True
                        break
                if matched:
                    continue
            p = parts[idx]
            if not p:
                out_p.append(p)
                idx += 1
                continue
            cp = _canonical_strict_token(p, rules, is_start=False, for_apply=for_apply)
            if cp is not None:
                out_p.append(cp)
            elif _is_micro_or_greek_unit(p) or "_" in p:
                out_p.append(p)
            elif p in rules.acronyms or (len(p) >= 3 and p.endswith("s") and p[:-1] in rules.acronyms):
                out_p.append(p)
            elif re.match(r"^[A-Z][a-z]+[A-Z]", p) or (len(p) >= 2 and p.isupper() and p.isalpha()):
                out_p.append(p)
            elif 0 < idx < n_parts - 1 and p.lower() in rules.headline_lower:
                out_p.append(p.lower())
            elif idx > 0 and p.lower() == "vs":  # ``Build-vs.-Buy`` splits at the period
                out_p.append("vs")
            else:
                out_p.append(p[0].upper() + p[1:])
            idx += 1
        return sep.join(out_p)
    if (len(w) >= 2 and w.isupper() and w.isalpha()) or re.match(r"^[A-Z][a-z]+[A-Z]", w) or "·" in w:
        return w
    if not is_edge and w.lower() in rules.headline_lower:
        return w.lower()
    return w[0].upper() + w[1:]


def transform_headline_case(text: str, *, for_apply: bool = False) -> str:
    """Transform an H1 or H2 heading text into headline-case (Title Case) form."""
    rules = _compile_bundle()
    if text in rules.skip_headings or text in rules.skip_titles:
        return text
    spans: List[str] = []
    invisible_tokens: set[str] = set()

    def stash(m: re.Match[str]) -> str:
        raw = m.group(0)
        placeholder = f"\x00PROTSPAN{len(spans)}\x00"
        spans.append(raw)
        if raw.startswith(("](", "][", "\\index{", "@", "\\ref{", "[^", "<!--", "{")) or (
            raw.startswith("<") and not raw.startswith("<http") and "@" not in raw
        ):
            invisible_tokens.add(placeholder)
        return placeholder

    work = _PROTECTED_HEADING_SPAN_RE.sub(stash, text)
    work = _CIRCA_RE.sub(stash, _LETTER_LABEL_RE.sub(stash, work))
    toks = [t for t in TOKEN_RE.findall(work) if t != ""]
    clauses: List[List[int]] = []
    cur: List[int] = []
    for idx, t in enumerate(toks):
        if t in {":", "—"}:
            clauses.append(cur)
            cur = []
        elif t in invisible_tokens:
            continue
        elif _is_headline_wordlike(t) or t.startswith("\x00PROTSPAN"):
            cur.append(idx)
    clauses.append(cur)
    edges = set()
    for cl in clauses:
        if cl:
            edges.add(cl[0])
            edges.add(cl[-1])

    out: List[str] = []
    for idx, t in enumerate(toks):
        if t.startswith("\x00PROTSPAN") or not _is_headline_wordlike(t):
            out.append(t)
        else:
            out.append(_headline_word(t, idx in edges, rules, for_apply=for_apply))
    # Apply named_terms BEFORE restoring protected spans so backtick code stays untouched
    res = _capitalize_names("".join(out), rules)
    for i, sp in enumerate(spans):
        res = res.replace(f"\x00PROTSPAN{i}\x00", sp)
    return res


def is_exempt_heading(text: str) -> bool:
    """Check if a section heading is exempt from case enforcement."""
    rules = _compile_bundle()
    return text == "Purpose" or text in rules.skip_headings or text in rules.skip_titles


def is_exempt_callout_title(text: str) -> bool:
    """Check if a callout title is exempt from case enforcement."""
    rules = _compile_bundle()
    return text in rules.skip_callout_titles or text in rules.skip_titles or text in rules.skip_headings


def transform_sentence_case(
    text: str,
    is_callout: bool = False,
    *,
    for_apply: bool = False,
) -> str:
    """Transform heading or callout title text into sentence-case form."""
    rules = _compile_bundle()
    if is_callout:
        if is_exempt_callout_title(text):
            return text
        axis = _parenthetical_axis(text, rules)
        return _fix_sentence_case(text, rules, axis, for_apply=for_apply)

    if is_exempt_heading(text):
        return text

    axis = _parenthetical_axis(text, rules)
    pre_text = _preprocess_math(text)
    new_text_raw = _fix_sentence_case(pre_text, rules, axis, for_apply=for_apply)
    return _postprocess_math(new_text_raw)


def _capitalize_names(text: str, rules: HeadingRules) -> str:
    """Write each of ``named_terms`` as listed: ``The fleet law`` becomes ``The Fleet Law``."""
    for name in rules.named_terms:
        text = re.sub(rf"\b{re.escape(name)}\b", name, text, flags=re.IGNORECASE)
    return text


_NON_HEADING_BLOCK_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1\s*>|\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}|(?<!\\)\$\$.*?(?<!\\)\$\$",
    re.IGNORECASE | re.DOTALL,
)


def _strip_ignore(src: str) -> set[int]:
    """Return line numbers (1-indexed) to skip: YAML front matter, fences, comments, scripts, TikZ, display math."""
    _, body_start = extract_frontmatter(src)
    skip: set[int] = set(range(1, body_start))
    src_no_html = re.sub(
        r"<!--.*?--!?>",
        lambda m: "\n" * (m.group(0).count("\n")),
        src,
        flags=re.DOTALL,
    )
    lines = src_no_html.split("\n")
    body_lines = ["" if idx < body_start - 1 else l for idx, l in enumerate(lines)]
    fence_mask = container_fenced_line_mask(body_lines)
    unmasked_lines: list[str] = []
    for i, line in enumerate(lines, 1):
        if i < body_start or fence_mask[i - 1]:
            skip.add(i)
            unmasked_lines.append("")
        else:
            unmasked_lines.append(line)
    unmasked_doc = "\n".join(unmasked_lines)
    for m in _NON_HEADING_BLOCK_RE.finditer(unmasked_doc):
        start_line = unmasked_doc.count("\n", 0, m.start()) + 1
        end_line = unmasked_doc.count("\n", 0, m.end()) + 1
        skip.update(range(start_line, end_line + 1))
    return skip


def heading_changes(src: str, *, for_apply: bool = False) -> List[Tuple[int, str, str]]:
    """Return (line, old_line, new_line) for each H1–H6 heading in a page that breaks the rule."""
    skip = _strip_ignore(src)
    lines = src.split("\n")
    changes: List[Tuple[int, str, str]] = []
    for i, line in enumerate(lines, 1):
        if i in skip:
            continue
        if for_apply and "\\index{" in line:
            continue
        m = HEADING_RE.match(line)
        if not m:
            continue
        hashes, text, attrs = m.group(1), m.group(2).strip(), (m.group(3) or "")
        if is_exempt_heading(text):
            continue
        level = len(hashes)
        new_text = (
            transform_headline_case(text, for_apply=for_apply)
            if level <= 2
            else transform_sentence_case(text, is_callout=False, for_apply=for_apply)
        )
        if new_text != text:
            new_line = f"{hashes} {new_text}{attrs}"
            changes.append((i, line.rstrip(), new_line))
    return changes


def _process_file(
    path: str,
    dry_run: bool = True,
    *,
    for_apply: bool = False,
) -> List[Tuple[int, str, str]]:
    """Return the changes one .qmd file needs, and write them unless ``dry_run`` is set."""
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    changes = heading_changes(src, for_apply=(for_apply or not dry_run))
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
    "DAM_AXES",
    "HEADING_RE",
    "HeadingRules",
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
    "transform_headline_case",
    "transform_sentence_case",
]
