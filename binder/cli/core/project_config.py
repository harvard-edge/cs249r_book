"""Project-level configuration and path resolution for Binder.

Separates book-owned rules, allowlists, and ratchet baselines under
``books/config/binder/`` from the compiler code under ``binder/``.
Never reads or creates ``.binder/`` (reserved by mybinder.org repo2docker).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_CONFIG_REL_PATH = Path("books/config/binder/binder.yaml")
DEFAULT_RULES_DIR = Path("books/config/binder/rules")
DEFAULT_BASELINES_DIR = Path("books/config/binder/baselines")

DEFAULT_MANIFEST_PATHS: dict[str, Path] = {
    "lycheeignore": Path("books/config/.lycheeignore"),
    "epoch_sustainability_manifest": Path(
        "books/vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json"
    ),
    "mit_press_au_queries": Path(
        "books/shared/scripts/mit_press/AU_QUERY_RESPONSES.md"
    ),
}

# Legacy relative locations checked ONLY inside an explicit repo_root (e.g.
# isolated tmp_path unit-test fixtures that still create legacy paths).
# Never used for writes and never leaks live-repo baselines into tmp_path.
_LEGACY_RULE_PATHS: dict[str, Path] = {
    "abbreviations.yaml": Path("binder/cli/data/abbreviations.yaml"),
    "concept_terms.yaml": Path("binder/cli/data/concept_terms.yaml"),
    "footnote_caps_allowlist.txt": Path("binder/cli/data/footnote_caps_allowlist.txt"),
    "heading_rules.yaml": Path("binder/cli/data/heading_rules.yaml"),
    "unit_token_allowlist.txt": Path("binder/cli/data/unit_token_allowlist.txt"),
}

_LEGACY_BASELINE_PATHS: dict[str, Path] = {
    "accepted_fps.json": Path("binder/tools/audit/accepted_fps.json"),
    "accepted_fps_notation.json": Path("binder/tools/audit/accepted_fps_notation.json"),
    "bib_lint_baseline.json": Path("binder/tools/bib_lint_baseline.json"),
    "bib_lint_style_baseline.json": Path("binder/tools/bib_lint_style_baseline.json"),
    "captions_baseline.json": Path("binder/tools/audit/baselines/captions_baseline.json"),
    "epubcheck-baseline.json": Path("binder/tools/audit/epubcheck-baseline.json"),
    "lego_units_baseline.json": Path("binder/tools/audit/lego_units_baseline.json"),
    "notation_strict_baseline.json": Path("binder/tools/audit/data/notation_strict_baseline.json"),
    "registry_migration_manifest.json": Path("binder/tools/audit/artifacts/registry_migration_manifest.json"),
    "reviewed_art.json": Path("binder/tools/scripts/margin_figures/reviewed_art.json"),
    "scaffold_citation_baseline.json": Path("binder/tools/audit/baselines/scaffold_citation_baseline.json"),
}

_LEGACY_MANIFEST_PATHS: dict[str, Path] = {
    "lycheeignore": Path("binder/config/linting/.lycheeignore"),
    "epoch_sustainability_manifest": Path("binder/tools/audits/epoch_sustainability_manifest.json"),
    "mit_press_au_queries": Path("binder/tools/scripts/mit_press/AU_QUERY_RESPONSES.md"),
}


@dataclass(frozen=True)
class ProjectConfig:
    """Loaded project configuration with clean defaults when binder.yaml is absent."""

    repo_root: Path
    config_path: Path | None
    rules_dir: Path = DEFAULT_RULES_DIR
    baselines_dir: Path = DEFAULT_BASELINES_DIR
    manifest_paths: Mapping[str, Path] = field(default_factory=lambda: dict(DEFAULT_MANIFEST_PATHS))
    volumes: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict)


def default_repo_root() -> Path:
    """Return the repository root containing ``binder/``."""
    return Path(__file__).resolve().parents[3]


def _normalize_repo_root(repo_root: Path | str | None) -> Path:
    if repo_root is None:
        return default_repo_root()
    root = Path(repo_root).resolve()
    # If a caller passes books/ directly, climb to repo root when books/config/binder
    # exists or when books/config sits next to a sibling binder/ directory.
    if root.name == "books" and (
        (root / "config" / "binder").is_dir()
        or ((root / "config").is_dir() and (root.parent / "binder").is_dir())
    ):
        return root.parent
    return root


@lru_cache(maxsize=32)
def _load_cached(resolved_root: Path) -> ProjectConfig:
    cfg_path = resolved_root / PROJECT_CONFIG_REL_PATH
    if not cfg_path.is_file():
        return ProjectConfig(repo_root=resolved_root, config_path=None)

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    data = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=loader) or {}
    if not isinstance(data, dict):
        data = {}

    paths_section = data.get("paths") if isinstance(data.get("paths"), dict) else {}
    rules_dir = Path(paths_section.get("rules_dir", DEFAULT_RULES_DIR))
    baselines_dir = Path(paths_section.get("baselines_dir", DEFAULT_BASELINES_DIR))

    manifest_paths = dict(DEFAULT_MANIFEST_PATHS)
    for key in DEFAULT_MANIFEST_PATHS:
        val = paths_section.get(key)
        if isinstance(val, str) and val.strip():
            manifest_paths[key] = Path(val.strip())

    volumes = data.get("volumes") if isinstance(data.get("volumes"), dict) else {}
    return ProjectConfig(
        repo_root=resolved_root,
        config_path=cfg_path,
        rules_dir=rules_dir,
        baselines_dir=baselines_dir,
        manifest_paths=manifest_paths,
        volumes=volumes,
        raw=data,
    )


def load_project_config(repo_root: Path | str | None = None) -> ProjectConfig:
    """Load ``books/config/binder/binder.yaml`` from *repo_root*, falling back to defaults."""
    return _load_cached(_normalize_repo_root(repo_root))


def clear_project_config_cache() -> None:
    """Clear the cached project configs (useful in tests that edit binder.yaml)."""
    _load_cached.cache_clear()


def resolve_rule_path(
    repo_root: Path | str | None,
    filename: str,
    *,
    allow_repo_fallback: bool = True,
) -> Path:
    """Resolve a book rule/allowlist file under ``books/config/binder/rules/``.

    Resolution order:
      1. ``<repo_root>/<cfg.rules_dir>/<filename>`` (canonical location).
      2. ``<repo_root>/<legacy_path>`` if a test fixture placed a file at the
         pre-migration path inside ``tmp_path``.
      3. When ``allow_repo_fallback=True`` (default) and ``repo_root`` differs
         from the checkout root, ``<checkout_root>/books/config/binder/rules/<filename>``
         so isolated ``tmp_path`` unit tests still inherit book dictionaries
         without copying ``books/config/binder/rules/`` into every fixture.
      4. Canonical path ``<repo_root>/<cfg.rules_dir>/<filename>`` (non-existent)
         so missing-file error messages name the canonical location.
    """
    cfg = load_project_config(repo_root)
    primary = cfg.repo_root / cfg.rules_dir / filename
    if primary.is_file():
        return primary

    legacy_rel = _LEGACY_RULE_PATHS.get(filename)
    if legacy_rel is not None:
        legacy = cfg.repo_root / legacy_rel
        if legacy.is_file():
            return legacy

    if allow_repo_fallback:
        checkout_root = default_repo_root()
        if cfg.repo_root != checkout_root:
            repo_primary = checkout_root / DEFAULT_RULES_DIR / filename
            if repo_primary.is_file():
                return repo_primary

    return primary


def resolve_baseline_path(
    repo_root: Path | str | None,
    filename: str,
    *,
    for_write: bool = False,
) -> Path:
    """Resolve a ratchet baseline / accept-list JSON under ``books/config/binder/baselines/``.

    CRITICAL ISOLATION GUARANTEE: Unlike rules, baselines NEVER fall back from
    an isolated ``tmp_path`` fixture to the checkout's live baselines. A unit
    test running against ``tmp_path`` starts with an empty baseline unless the
    test explicitly creates a baseline inside ``tmp_path``.

    Resolution order:
      1. If ``for_write=True``, always return ``<repo_root>/<cfg.baselines_dir>/<filename>``.
      2. ``<repo_root>/<cfg.baselines_dir>/<filename>`` if it exists.
      3. ``<repo_root>/<legacy_path>`` if an isolated test fixture placed a
         baseline at the pre-migration relative path inside ``repo_root``.
      4. Canonical path ``<repo_root>/<cfg.baselines_dir>/<filename>`` (non-existent).
    """
    cfg = load_project_config(repo_root)
    primary = cfg.repo_root / cfg.baselines_dir / filename
    if for_write or primary.is_file():
        return primary

    legacy_rel = _LEGACY_BASELINE_PATHS.get(filename)
    if legacy_rel is not None:
        legacy = cfg.repo_root / legacy_rel
        if legacy.is_file():
            return legacy

    return primary


def resolve_manifest_path(
    repo_root: Path | str | None,
    key: str,
    *,
    for_write: bool = False,
) -> Path:
    """Resolve a named book manifest path (e.g. ``epoch_sustainability_manifest``)."""
    cfg = load_project_config(repo_root)
    rel = cfg.manifest_paths.get(key)
    if rel is None:
        raise KeyError(f"Unknown project manifest key: {key!r}")
    primary = cfg.repo_root / rel
    if for_write or primary.is_file():
        return primary

    legacy_rel = _LEGACY_MANIFEST_PATHS.get(key)
    if legacy_rel is not None:
        legacy = cfg.repo_root / legacy_rel
        if legacy.is_file():
            return legacy

    return primary
