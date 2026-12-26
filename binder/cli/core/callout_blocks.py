"""Single source-of-truth loader for ``books/config/shared/base/custom-numbered-blocks.yml``.

Lives in ``cli/core/`` with zero imports from ``topics/`` or ``cli/commands/`` so
all callout, cross-reference, dataset, bibliography, and layout modules share
one canonical definition of callout classes, numbering prefixes, untitled box
classes, and reference nouns.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from binder.cli.core.project_config import default_repo_root

BLOCKS_FILE = "books/config/shared/base/custom-numbered-blocks.yml"

QUARTO_BUILTIN_CALLOUTS: frozenset[str] = frozenset(
    f"callout-{name}" for name in ("note", "tip", "warning", "caution", "important")
)

# Prose noun patterns corresponding to each numbered callout prefix.
# ("notebook" is kept beside "napkin math" for nbk so callout-ref-case can report it.)
_DEFAULT_NOUN_PATTERNS: dict[str, str] = {
    "nbk": r"notebooks?|napkin[ -]math",
    "pri": r"principles?",
    "dfn": r"definitions?|invariants?",
    "exmp": r"examples?",
    "lhs": r"lighthouses?",
    "psp": r"(?:systems )?perspectives?",
    "thrm": r"theorems?",
    "chk": r"checkpoints?",
    "cs": r"case stud(?:y|ies)",
    "ws": r"war stor(?:y|ies)",
}

_FALLBACK_PREFIXES: tuple[str, ...] = (
    "exmp", "thrm", "chk", "dfn", "lhs", "nbk", "pri", "psp", "cs", "ws"
)


@lru_cache(maxsize=16)
def _raw_classes(blocks_path: Path) -> dict[str, dict[str, Any]]:
    if not blocks_path.is_file():
        return {}
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    config = yaml.load(blocks_path.read_text(encoding="utf-8"), Loader=loader) or {}
    fm = config.get("filter-metadata") if isinstance(config, dict) else {}
    if not isinstance(fm, dict):
        return {}
    merged: dict[str, dict[str, Any]] = {}
    for ext in fm.values():
        if isinstance(ext, dict) and isinstance(ext.get("classes"), dict):
            for cls_name, meta in ext["classes"].items():
                if isinstance(cls_name, str) and isinstance(meta, dict):
                    merged[cls_name] = dict(meta)
    return merged


def clear_callout_blocks_cache() -> None:
    """Clear cached callout metadata (for unit tests modifying tmp_path)."""
    _raw_classes.cache_clear()


def allowed_callout_types(blocks_file: Path | None = None) -> frozenset[str]:
    """Return Quarto's built-in callout classes unioned with book-configured classes."""
    path = (default_repo_root() / BLOCKS_FILE) if blocks_file is None else Path(blocks_file)
    names = _raw_classes(path.resolve())
    return QUARTO_BUILTIN_CALLOUTS | frozenset(n for n in names if n.startswith("callout-"))


def numbered_prefixes(repo_root: Path | None = None) -> tuple[str, ...]:
    """Return numbered callout label prefixes sorted longest-first."""
    root = default_repo_root() if repo_root is None else Path(repo_root)
    path = (root / BLOCKS_FILE).resolve()
    classes = _raw_classes(path)
    if not classes and root.resolve() != default_repo_root().resolve():
        classes = _raw_classes((default_repo_root() / BLOCKS_FILE).resolve())
    found = {
        str(meta["prefix"]).strip()
        for meta in classes.values()
        if isinstance(meta.get("prefix"), str) and str(meta["prefix"]).strip()
    }
    if not found:
        return _FALLBACK_PREFIXES
    return tuple(sorted(found, key=lambda p: (-len(p), p)))


def local_numbered_prefixes(repo_root: Path | None = None) -> tuple[str, ...]:
    """Return chapter-local numbered callout prefixes (excluding global ``pri`` and ``cs``)."""
    return tuple(p for p in numbered_prefixes(repo_root) if p not in {"pri", "cs"})


def callout_nouns(repo_root: Path | None = None) -> dict[str, str]:
    """Return mapping of numbered callout prefix -> regex matching its prose noun(s)."""
    import re

    root = default_repo_root() if repo_root is None else Path(repo_root)
    path = (root / BLOCKS_FILE).resolve()
    classes = _raw_classes(path)
    if not classes and repo_root is None:
        classes = _raw_classes((default_repo_root() / BLOCKS_FILE).resolve())
    nouns = dict(_DEFAULT_NOUN_PATTERNS)
    for meta in classes.values():
        prefix = meta.get("prefix")
        if not isinstance(prefix, str) or not prefix.strip():
            continue
        explicit_reflabel = meta.get("reflabel")
        if isinstance(explicit_reflabel, str) and explicit_reflabel.strip():
            rl = explicit_reflabel.strip().lower()
            if prefix not in nouns or (prefix != "nbk" or rl != "napkin math"):
                nouns[prefix] = re.escape(rl) + "s?"
        elif prefix not in nouns:
            raw_label = str(meta.get("label") or prefix).strip().lower()
            nouns[prefix] = re.escape(raw_label) + "s?"
    return nouns


def duplicate_callout_nouns(repo_root: Path | None = None) -> tuple[str, ...]:
    """Return plain singular nouns used before ``\\ref{...}`` for duplicate-noun checks."""
    root = default_repo_root() if repo_root is None else Path(repo_root)
    classes = _raw_classes((root / BLOCKS_FILE).resolve())
    words = {
        "example", "notebook", "napkin math", "principle", "theorem",
        "checkpoint", "war story", "perspective", "systems perspective",
        "definition", "case study", "lighthouse",
    }
    for meta in classes.values():
        if meta.get("prefix"):
            for key in ("label", "reflabel"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    words.add(val.strip().lower())
    return tuple(sorted(words, key=lambda s: (-len(s), s)))
