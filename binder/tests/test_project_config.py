"""Unit tests for binder.cli.core.project_config path resolution."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from binder.cli.core.project_config import (
    DEFAULT_BASELINES_DIR,
    DEFAULT_MANIFEST_PATHS,
    DEFAULT_RULES_DIR,
    PROJECT_CONFIG_REL_PATH,
    clear_project_config_cache,
    default_repo_root,
    load_project_config,
    resolve_baseline_path,
    resolve_manifest_path,
    resolve_rule_path,
)

EXPECTED_RULE_FILES = (
    "abbreviations.yaml",
    "concept_terms.yaml",
    "footnote_caps_allowlist.txt",
    "heading_rules.yaml",
    "unit_token_allowlist.txt",
)

EXPECTED_BASELINE_FILES = (
    "accepted_fps.json",
    "accepted_fps_notation.json",
    "bib_lint_baseline.json",
    "bib_lint_style_baseline.json",
    "captions_baseline.json",
    "epubcheck-baseline.json",
    "lego_units_baseline.json",
    "notation_strict_baseline.json",
    "registry_migration_manifest.json",
    "reviewed_art.json",
    "scaffold_citation_baseline.json",
)


def test_load_project_config_from_live_repo() -> None:
    repo = default_repo_root()
    cfg = load_project_config(repo)
    assert cfg.repo_root == repo
    assert cfg.config_path == repo / PROJECT_CONFIG_REL_PATH
    assert cfg.config_path.is_file()
    assert cfg.rules_dir == DEFAULT_RULES_DIR
    assert cfg.baselines_dir == DEFAULT_BASELINES_DIR
    assert set(cfg.volumes.keys()) == {"vol1", "vol2", "vol3", "vol4"}
    assert set(cfg.manifest_paths.keys()) == set(DEFAULT_MANIFEST_PATHS.keys())
    assert not (repo / ".binder").exists()


def test_load_project_config_normalizes_books_dir() -> None:
    repo = default_repo_root()
    cfg = load_project_config(repo / "books")
    assert cfg.repo_root == repo
    assert cfg.config_path == repo / PROJECT_CONFIG_REL_PATH


def test_normalize_repo_root_climbs_from_books_without_binder_sibling(tmp_path: Path) -> None:
    clear_project_config_cache()
    books_dir = tmp_path / "books"
    baseline = books_dir / "config" / "binder" / "baselines" / "bib_lint_baseline.json"
    baseline.parent.mkdir(parents=True)
    baseline.write_text('{"allowed": []}\n', encoding="utf-8")

    # No tmp_path/binder directory exists, yet passing books/ must climb to tmp_path.
    assert not (tmp_path / "binder").exists()
    cfg = load_project_config(books_dir)
    assert cfg.repo_root == tmp_path.resolve()
    assert resolve_baseline_path(books_dir, "bib_lint_baseline.json") == baseline.resolve()
    clear_project_config_cache()


def test_load_project_config_defaults_without_manifest(tmp_path: Path) -> None:
    clear_project_config_cache()
    cfg = load_project_config(tmp_path)
    assert cfg.repo_root == tmp_path.resolve()
    assert cfg.config_path is None
    assert cfg.rules_dir == DEFAULT_RULES_DIR
    assert cfg.baselines_dir == DEFAULT_BASELINES_DIR
    assert cfg.volumes == {}


def test_load_project_config_custom_paths(tmp_path: Path) -> None:
    clear_project_config_cache()
    cfg_file = tmp_path / PROJECT_CONFIG_REL_PATH
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        "schema_version: 1\n"
        "paths:\n"
        "  rules_dir: custom/rules\n"
        "  baselines_dir: custom/baselines\n"
        "  lycheeignore: custom/.lycheeignore\n",
        encoding="utf-8",
    )
    cfg = load_project_config(tmp_path)
    assert cfg.config_path == cfg_file.resolve()
    assert cfg.rules_dir == Path("custom/rules")
    assert cfg.baselines_dir == Path("custom/baselines")
    assert cfg.manifest_paths["lycheeignore"] == Path("custom/.lycheeignore")
    clear_project_config_cache()


@pytest.mark.parametrize("filename", EXPECTED_RULE_FILES)
def test_resolve_rule_path_live_repo(filename: str) -> None:
    repo = default_repo_root()
    resolved = resolve_rule_path(repo, filename)
    assert resolved == repo / DEFAULT_RULES_DIR / filename
    assert resolved.is_file()


def test_resolve_rule_path_tmp_path_precedence_and_fallback(tmp_path: Path) -> None:
    repo = default_repo_root()
    # 1. Empty tmp_path with fallback enabled inherits checkout dictionary.
    assert resolve_rule_path(tmp_path, "abbreviations.yaml") == (
        repo / DEFAULT_RULES_DIR / "abbreviations.yaml"
    )
    # 2. With fallback disabled, points to canonical path inside tmp_path.
    assert resolve_rule_path(
        tmp_path, "abbreviations.yaml", allow_repo_fallback=False
    ) == (tmp_path.resolve() / DEFAULT_RULES_DIR / "abbreviations.yaml")

    # 3. Legacy fixture inside tmp_path beats checkout fallback.
    legacy = tmp_path / "binder" / "cli" / "data" / "abbreviations.yaml"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("abbreviations: []\n", encoding="utf-8")
    assert resolve_rule_path(tmp_path, "abbreviations.yaml") == legacy.resolve()

    # 4. Canonical fixture inside tmp_path beats legacy fixture.
    canonical = tmp_path / DEFAULT_RULES_DIR / "abbreviations.yaml"
    canonical.parent.mkdir(parents=True)
    canonical.write_text("abbreviations: []\n", encoding="utf-8")
    assert resolve_rule_path(tmp_path, "abbreviations.yaml") == canonical.resolve()


@pytest.mark.parametrize("filename", EXPECTED_BASELINE_FILES)
def test_resolve_baseline_path_live_repo(filename: str) -> None:
    repo = default_repo_root()
    resolved = resolve_baseline_path(repo, filename)
    assert resolved == repo / DEFAULT_BASELINES_DIR / filename
    assert resolved.is_file()


def test_resolve_baseline_path_never_leaks_live_repo_into_tmp_path(tmp_path: Path) -> None:
    # Isolated tmp_path MUST NOT inherit live repo baselines.
    resolved = resolve_baseline_path(tmp_path, "bib_lint_baseline.json")
    expected = tmp_path.resolve() / DEFAULT_BASELINES_DIR / "bib_lint_baseline.json"
    assert resolved == expected
    assert not resolved.exists()

    # Legacy fixture placed inside tmp_path IS discovered for reads.
    legacy = tmp_path / "binder" / "tools" / "bib_lint_baseline.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}\n", encoding="utf-8")
    assert resolve_baseline_path(tmp_path, "bib_lint_baseline.json") == legacy.resolve()

    # Writes ALWAYS target the canonical location even if a legacy file exists.
    assert (
        resolve_baseline_path(tmp_path, "bib_lint_baseline.json", for_write=True)
        == expected
    )


@pytest.mark.parametrize("key", tuple(DEFAULT_MANIFEST_PATHS.keys()))
def test_resolve_manifest_path_live_repo(key: str) -> None:
    repo = default_repo_root()
    resolved = resolve_manifest_path(repo, key)
    assert resolved == repo / DEFAULT_MANIFEST_PATHS[key]
    assert resolved.is_file()


def test_resolve_manifest_path_unknown_key_and_legacy_fallback(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        resolve_manifest_path(tmp_path, "nonexistent_key")

    legacy = tmp_path / "binder" / "tools" / "audits" / "epoch_sustainability_manifest.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}\n", encoding="utf-8")
    assert (
        resolve_manifest_path(tmp_path, "epoch_sustainability_manifest")
        == legacy.resolve()
    )
    assert resolve_manifest_path(
        tmp_path, "epoch_sustainability_manifest", for_write=True
    ) == (tmp_path.resolve() / DEFAULT_MANIFEST_PATHS["epoch_sustainability_manifest"])


def test_standalone_pythonpath_binder_tools_bridge() -> None:
    repo = default_repo_root()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(repo / "binder" / "tools")
    code = (
        "from audit._project_config import REPO_ROOT, resolve_baseline_path, resolve_rule_path\n"
        "p_rule = resolve_rule_path(REPO_ROOT, 'abbreviations.yaml')\n"
        "p_base = resolve_baseline_path(REPO_ROOT, 'accepted_fps.json')\n"
        "assert p_rule.is_file(), p_rule\n"
        "assert p_base.is_file(), p_base\n"
        "print(p_rule.relative_to(REPO_ROOT))\n"
        "print(p_base.relative_to(REPO_ROOT))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo / "binder" / "tools"),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.strip().splitlines()
    assert lines == [
        "books/config/binder/rules/abbreviations.yaml",
        "books/config/binder/baselines/accepted_fps.json",
    ]
