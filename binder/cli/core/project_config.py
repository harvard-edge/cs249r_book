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
SUPPORTED_SCHEMA_VERSIONS: frozenset[int] = frozenset({1})
DEFAULT_PROJECT_TITLE = "Machine Learning Systems"
DEFAULT_BOOKS_DIR = Path("books")
DEFAULT_VOLUME_NAMES: tuple[str, ...] = ("vol1", "vol2", "vol3", "vol4")
DEFAULT_BIBLIOGRAPHY_PATHS: dict[str, Path] = {
    "master": Path("bibs/references.bib"),
    "manifest": Path("bibs/manifest.json"),
    "inbox": Path("bibs/inbox.bib"),
}
DEFAULT_RULES_DIR = Path("books/config/binder/rules")
DEFAULT_RULE_FILES: tuple[str, ...] = (
    "abbreviations.yaml",
    "bib_terms.yaml",
    "concept_terms.yaml",
    "footnote_caps_allowlist.txt",
    "heading_rules.yaml",
    "index_allowlist.yaml",
    "mitpress_terms.yaml",
    "spelling_prose_allowlist.txt",
    "spelling_tikz_allowlist.txt",
    "unit_token_allowlist.txt",
)
DEFAULT_BASELINES_DIR = Path("books/config/binder/baselines")

DEFAULT_MANIFEST_PATHS: dict[str, Path] = {
    "lycheeignore": Path("books/config/.lycheeignore"),
    "epoch_sustainability_manifest": Path(
        "books/vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json"
    ),
}

_ROMAN_NUMERALS: dict[int, str] = {
    1: "I",
    2: "II",
    3: "III",
    4: "IV",
    5: "V",
    6: "VI",
    7: "VII",
    8: "VIII",
    9: "IX",
    10: "X",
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
    "scaffold_citation_baseline.json": Path("binder/tools/audit/baselines/scaffold_citation_baseline.json"),
}

_LEGACY_MANIFEST_PATHS: dict[str, Path] = {
    "lycheeignore": Path("binder/config/linting/.lycheeignore"),
    "epoch_sustainability_manifest": Path("binder/tools/audits/epoch_sustainability_manifest.json"),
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
    project_title: str = DEFAULT_PROJECT_TITLE
    books_dir: Path = DEFAULT_BOOKS_DIR
    bibliography_paths: Mapping[str, Path] = field(
        default_factory=lambda: dict(DEFAULT_BIBLIOGRAPHY_PATHS)
    )
    schema_version: int = 1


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
    data = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=loader)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(
            f"{cfg_path} must be a YAML mapping (got {type(data).__name__})."
        )

    raw_version = data.get("schema_version")
    if raw_version is None:
        raise ValueError(
            f"{cfg_path} is missing required 'schema_version' "
            f"(supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})."
        )
    if isinstance(raw_version, bool) or not isinstance(raw_version, int):
        raise ValueError(
            f"{cfg_path} has non-integer 'schema_version': {raw_version!r} "
            f"(supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})."
        )
    if raw_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"{cfg_path} declares unsupported schema_version={raw_version!r} "
            f"(supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})."
        )

    project_section = data.get("project") if isinstance(data.get("project"), dict) else {}
    raw_title = project_section.get("title")
    project_title = (
        raw_title.strip()
        if isinstance(raw_title, str) and raw_title.strip()
        else DEFAULT_PROJECT_TITLE
    )
    raw_books_dir = project_section.get("books_dir")
    books_dir = (
        Path(raw_books_dir.strip())
        if isinstance(raw_books_dir, str) and raw_books_dir.strip()
        else DEFAULT_BOOKS_DIR
    )
    bib_section = (
        project_section.get("bibliography")
        if isinstance(project_section.get("bibliography"), dict)
        else {}
    )
    bibliography_paths = dict(DEFAULT_BIBLIOGRAPHY_PATHS)
    for key in DEFAULT_BIBLIOGRAPHY_PATHS:
        val = bib_section.get(key)
        if isinstance(val, str) and val.strip():
            bibliography_paths[key] = Path(val.strip())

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
        project_title=project_title,
        books_dir=books_dir,
        bibliography_paths=bibliography_paths,
        schema_version=raw_version,
    )


def load_project_config(repo_root: Path | str | None = None) -> ProjectConfig:
    """Load ``books/config/binder/binder.yaml`` from *repo_root*, falling back to defaults."""
    return _load_cached(_normalize_repo_root(repo_root))


def clear_project_config_cache() -> None:
    """Clear the cached project configs (useful in tests that edit binder.yaml)."""
    _load_cached.cache_clear()


def resolve_books_dir(repo_root: Path | str | None = None) -> Path:
    """Resolve the configured book content directory (default ``<repo_root>/books``)."""
    cfg = load_project_config(repo_root)
    return cfg.repo_root / cfg.books_dir


def resolve_volume_names(repo_root: Path | str | None = None) -> list[str]:
    """Return configured volume directory names from ``binder.yaml`` in declaration order.

    Falls back to ``["vol1", "vol2", "vol3", "vol4"]`` when ``binder.yaml`` is
    absent or declares no ``volumes`` entries.
    """
    cfg = load_project_config(repo_root)
    if cfg.volumes:
        return [str(vol) for vol in cfg.volumes.keys()]
    return list(DEFAULT_VOLUME_NAMES)


def resolve_volume_pdf(vol: str, repo_root: Path | str | None = None) -> str:
    """Return the PDF artifact filename for *vol* from ``binder.yaml`` with dynamic fallback."""
    cfg = load_project_config(repo_root)
    vol_cfg = cfg.volumes.get(vol)
    if isinstance(vol_cfg, Mapping):
        pdf_name = vol_cfg.get("pdf")
        if isinstance(pdf_name, str) and pdf_name.strip():
            return pdf_name.strip()
    if vol == "tinytorch":
        return "TinyTorch.pdf"
    if vol.startswith("vol") and vol[3:].isdigit():
        return f"Machine-Learning-Systems-Vol{vol[3:]}.pdf"
    return f"{vol.capitalize()}.pdf"


def resolve_volume_title(vol: str, repo_root: Path | str | None = None) -> str:
    """Return the human-readable volume title for *vol* from ``binder.yaml`` with safe fallback."""
    cfg = load_project_config(repo_root)
    vol_cfg = cfg.volumes.get(vol)
    if isinstance(vol_cfg, Mapping):
        title = vol_cfg.get("title")
        if isinstance(title, str) and title.strip():
            return title.strip()
    if vol.startswith("vol") and vol[3:].isdigit():
        num = int(vol[3:])
        return f"Volume {_ROMAN_NUMERALS.get(num, str(num))}"
    if vol == "tinytorch":
        return "TinyTorch"
    return vol.capitalize()


def resolve_bib_path(key: str, repo_root: Path | str | None = None) -> Path:
    """Resolve a configured bibliography path (``master``, ``manifest``, or ``inbox``)."""
    cfg = load_project_config(repo_root)
    rel = cfg.bibliography_paths.get(key)
    if rel is None:
        raise KeyError(f"Unknown bibliography path key: {key!r}")
    return cfg.repo_root / rel


def resolve_lycheeignore_path(repo_root: Path | str | None = None) -> Path:
    """Resolve the configured ``.lycheeignore`` path (default ``books/config/.lycheeignore``)."""
    return resolve_manifest_path(repo_root, "lycheeignore")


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
