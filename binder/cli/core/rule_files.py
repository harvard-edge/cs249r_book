"""Read and derive canonical word lists and editorial rules from ``books/config/binder/rules``.

A list that a project does not have is empty. A file that cannot be parsed raises.
All derived term views (heading acronyms, prose strict-case map, leading-lowercase
sentence/index allowlist, and aspell domain tokens) compute from ``terms.yaml`` so
no technical term is duplicated across multiple rule files.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from binder.cli.core.project_config import default_repo_root, resolve_rule_path


@lru_cache(maxsize=None)
def rule_data(
    filename: str,
    *,
    repo_root: Path | None = None,
    allow_repo_fallback: bool = True,
) -> dict[str, Any]:
    """Return a YAML rule file under ``books/config/binder/rules`` as a dictionary."""
    if repo_root is None and allow_repo_fallback:
        path = resolve_rule_path(default_repo_root(), filename)
    else:
        root = default_repo_root() if repo_root is None else Path(repo_root).resolve()
        path = resolve_rule_path(root, filename, allow_repo_fallback=allow_repo_fallback)
    if not path.is_file():
        return {}
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    loaded = yaml.load(path.read_text(encoding="utf-8"), Loader=loader)
    return loaded if isinstance(loaded, dict) else {}


@lru_cache(maxsize=None)
def rule_terms(
    filename: str,
    section: str | None = None,
    *,
    repo_root: Path | None = None,
    allow_repo_fallback: bool = True,
) -> frozenset[str]:
    """Return a set of terms from a YAML rule section (or a legacy line-based ``.txt`` fixture)."""
    if repo_root is None and allow_repo_fallback:
        path = resolve_rule_path(default_repo_root(), filename)
    else:
        root = default_repo_root() if repo_root is None else Path(repo_root).resolve()
        path = resolve_rule_path(root, filename, allow_repo_fallback=allow_repo_fallback)
    if not path.is_file():
        return frozenset()
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = rule_data(
            filename, repo_root=repo_root, allow_repo_fallback=allow_repo_fallback
        )
        if section is not None:
            raw = data.get(section)
            if isinstance(raw, dict):
                return frozenset(str(k).strip() for k in raw if str(k).strip())
            if isinstance(raw, list):
                return frozenset(str(x).strip() for x in raw if str(x).strip())
            return frozenset()
        out: set[str] = set()
        for k, val in data.items():
            if k == "schema_version":
                continue
            if isinstance(val, dict):
                out.update(str(item).strip() for item in val if str(item).strip())
            elif isinstance(val, list):
                out.update(str(item).strip() for item in val if str(item).strip())
        return frozenset(out)
    lines = path.read_text(encoding="utf-8").splitlines()
    return frozenset(line.split("#", 1)[0].strip() for line in lines) - {""}


@lru_cache(maxsize=16)
def strict_case_map(
    repo_root: Path | None = None,
    *,
    allow_repo_fallback: bool = True,
) -> dict[str, tuple[str, ...]]:
    """Return ``lowercase_token -> tuple_of_valid_canonical_forms`` from ``terms.yaml``."""
    data = rule_data("terms.yaml", repo_root=repo_root, allow_repo_fallback=allow_repo_fallback)
    mapping: dict[str, tuple[str, ...]] = {}
    plural_roots = set(data.get("strict_plural_roots") or [])
    for term in data.get("strict_case") or []:
        t = str(term).strip()
        if t:
            mapping[t.lower()] = (t,)
            if t in plural_roots:
                mapping[t.lower() + "s"] = (t + "s",)
    for grp in data.get("variant_groups") or []:
        if isinstance(grp, list) and grp:
            variants = tuple(str(x).strip() for x in grp if str(x).strip())
            if variants:
                key = variants[0].lower()
                mapping[key] = variants
                mapping[key + "s"] = tuple(v + "s" for v in variants)
    return mapping


@lru_cache(maxsize=16)
def all_heading_proper_tokens(
    repo_root: Path | None = None,
    *,
    allow_repo_fallback: bool = True,
) -> frozenset[str]:
    """Return every proper noun / acronym preserved in headings (from ``terms.yaml`` + overrides)."""
    tdata = rule_data("terms.yaml", repo_root=repo_root, allow_repo_fallback=allow_repo_fallback)
    hdata = rule_data(
        "heading_rules.yaml", repo_root=repo_root, allow_repo_fallback=allow_repo_fallback
    )
    tokens: set[str] = set()
    for term in tdata.get("strict_case") or []:
        tokens.add(str(term))
    for root in tdata.get("strict_plural_roots") or []:
        tokens.add(f"{root}s")
    for grp in tdata.get("variant_groups") or []:
        if isinstance(grp, list):
            for v in grp:
                tokens.add(str(v))
                tokens.add(f"{v}s")
    for term in tdata.get("heading_preserve_only") or []:
        tokens.add(str(term))
    for term in hdata.get("acronyms_and_proper_nouns") or []:
        tokens.add(str(term))
    return frozenset(t for t in tokens if t)


@lru_cache(maxsize=16)
def lowercase_initial_terms(
    repo_root: Path | None = None,
    *,
    allow_repo_fallback: bool = True,
) -> frozenset[str]:
    """Return canonical terms whose first character is lowercase (e.g. ``cuDNN``, ``gRPC``, ``vLLM``)."""
    tdata = rule_data("terms.yaml", repo_root=repo_root, allow_repo_fallback=allow_repo_fallback)
    out: set[str] = set()
    for term in tdata.get("strict_case") or []:
        t = str(term).strip()
        if t and t[0].islower():
            out.add(t)
            if t in set(tdata.get("strict_plural_roots") or []):
                out.add(f"{t}s")
    for term in tdata.get("heading_preserve_only") or []:
        t = str(term).strip()
        if t and t[0].islower():
            out.add(t)
    return frozenset(out)


@lru_cache(maxsize=8)
def aspell_prose_allowlist() -> frozenset[str]:
    """Return lowercase prose allowlist combining ``spelling_allowlist.yaml`` and ``terms.yaml``."""
    explicit = set(rule_terms("spelling_allowlist.yaml", "prose"))
    for tok in all_heading_proper_tokens():
        for part in tok.replace("-", " ").replace("/", " ").replace(".", " ").split():
            if part.isalpha():
                explicit.add(part.lower())
    return frozenset(explicit)


def clear_rule_caches() -> None:
    """Clear all cached rule dictionaries, derived sets, and compiled topic patterns."""
    import sys

    rule_data.cache_clear()
    rule_terms.cache_clear()
    strict_case_map.cache_clear()
    all_heading_proper_tokens.cache_clear()
    lowercase_initial_terms.cache_clear()
    aspell_prose_allowlist.cache_clear()

    for mod_name, fn_names in (
        ("binder.topics.prose.format", ("_rules",)),
        ("binder.topics.prose.compound_prefix", ("_hyphenated_pattern",)),
        ("binder.topics.prose.concept_caps", ("_exempt_principles_pattern",)),
        ("binder.topics.prose.abbreviation_first_use", ("_abbreviations", "_any_abbreviation")),
        ("binder.topics.refs.callout_ref_case", ("_compiled",)),
        ("binder.topics.refs.callout_ref_noun", ("_compiled",)),
        ("binder.topics.refs.callout_ref_form", ("_compiled",)),
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            for fn_name in fn_names:
                fn = getattr(mod, fn_name, None)
                if hasattr(fn, "cache_clear"):
                    fn.cache_clear()
