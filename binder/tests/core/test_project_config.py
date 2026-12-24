"""Unit tests for binder.cli.core.project_config path resolution."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from binder.cli.core.config import ConfigManager
from binder.cli.core.project_config import (
    DEFAULT_BASELINES_DIR,
    DEFAULT_BIBLIOGRAPHY_PATHS,
    DEFAULT_BOOKS_DIR,
    DEFAULT_MANIFEST_PATHS,
    DEFAULT_PROJECT_TITLE,
    DEFAULT_RULES_DIR,
    DEFAULT_RULE_FILES,
    DEFAULT_VOLUME_NAMES,
    PROJECT_CONFIG_REL_PATH,
    SUPPORTED_SCHEMA_VERSIONS,
    clear_project_config_cache,
    default_repo_root,
    load_project_config,
    resolve_baseline_path,
    resolve_bib_path,
    resolve_books_dir,
    resolve_lycheeignore_path,
    resolve_manifest_path,
    resolve_rule_path,
    resolve_volume_names,
    resolve_volume_pdf,
    resolve_volume_title,
)

EXPECTED_RULE_FILES = (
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

EXPECTED_BASELINE_FILES = (
    "accepted_fps.json",
    "bib_lint_baseline.json",
    "bib_lint_style_baseline.json",
    "captions_baseline.json",
    "registry_migration_manifest.json",
)


def test_default_rule_files_matches_expected_list() -> None:
    assert DEFAULT_RULE_FILES == EXPECTED_RULE_FILES


def test_load_project_config_from_live_repo() -> None:
    repo = default_repo_root()
    cfg = load_project_config(repo)
    assert cfg.repo_root == repo
    assert cfg.config_path == repo / PROJECT_CONFIG_REL_PATH
    assert cfg.config_path.is_file()
    assert SUPPORTED_SCHEMA_VERSIONS == {1}
    assert cfg.schema_version == 1
    assert cfg.project_title == DEFAULT_PROJECT_TITLE
    assert resolve_books_dir(repo) == repo / DEFAULT_BOOKS_DIR
    assert cfg.rules_dir == DEFAULT_RULES_DIR
    assert cfg.baselines_dir == DEFAULT_BASELINES_DIR
    assert set(cfg.volumes.keys()) == {"vol1", "vol2", "vol3", "vol4"}
    assert set(cfg.manifest_paths.keys()) == set(DEFAULT_MANIFEST_PATHS.keys())
    assert "mit_press_au_queries" not in cfg.manifest_paths
    assert "mit_press_au_queries" not in (cfg.raw.get("paths") or {})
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


def test_config_manager_finds_the_repository_from_a_build_folder(tmp_path: Path) -> None:
    """CI checks a finished PDF from inside books/_build/pdf-volN."""
    clear_project_config_cache()
    built = tmp_path / "books" / "_build" / "pdf-vol1"
    built.mkdir(parents=True)
    (tmp_path / "books" / "config").mkdir()

    manager = ConfigManager(built)
    assert manager.root_dir == tmp_path.resolve()
    assert manager.book_dir == tmp_path.resolve() / "books"
    clear_project_config_cache()


def test_load_project_config_defaults_without_manifest(tmp_path: Path) -> None:
    clear_project_config_cache()
    cfg = load_project_config(tmp_path)
    assert cfg.repo_root == tmp_path.resolve()
    assert cfg.config_path is None
    assert cfg.project_title == DEFAULT_PROJECT_TITLE
    assert resolve_books_dir(tmp_path) == tmp_path.resolve() / DEFAULT_BOOKS_DIR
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


def test_project_config_resolvers_live_repo() -> None:
    repo = default_repo_root()
    assert resolve_books_dir(repo) == repo / DEFAULT_BOOKS_DIR
    assert resolve_volume_names(repo) == list(DEFAULT_VOLUME_NAMES)
    assert resolve_volume_pdf("vol1", repo) == "Machine-Learning-Systems-Vol1.pdf"
    assert resolve_volume_pdf("vol4", repo) == "Machine-Learning-Systems-Vol4.pdf"
    assert resolve_volume_pdf("vol5", repo) == "Machine-Learning-Systems-Vol5.pdf"
    assert resolve_volume_title("vol1", repo) == "Volume I: Introduction to Machine Learning Systems"
    assert resolve_volume_title("vol4", repo) == "Volume IV: Physical AI Systems"
    for key, rel in DEFAULT_BIBLIOGRAPHY_PATHS.items():
        assert resolve_bib_path(key, repo) == repo / rel
    assert resolve_lycheeignore_path(repo) == repo / "books/config/.lycheeignore"
    assert resolve_lycheeignore_path(repo).is_file()


def test_project_config_resolvers_defaults_and_custom_yaml(tmp_path: Path) -> None:
    clear_project_config_cache()
    # Safe defaults when binder.yaml is absent
    assert resolve_books_dir(tmp_path) == tmp_path.resolve() / "books"
    assert resolve_volume_names(tmp_path) == ["vol1", "vol2", "vol3", "vol4"]
    assert resolve_volume_pdf("vol2", tmp_path) == "Machine-Learning-Systems-Vol2.pdf"
    assert resolve_volume_title("vol3", tmp_path) == "Volume III"
    assert resolve_bib_path("master", tmp_path) == tmp_path.resolve() / "bibs/references.bib"
    assert resolve_bib_path("manifest", tmp_path) == tmp_path.resolve() / "bibs/manifest.json"
    assert resolve_bib_path("inbox", tmp_path) == tmp_path.resolve() / "bibs/inbox.bib"
    assert resolve_lycheeignore_path(tmp_path) == tmp_path.resolve() / "books/config/.lycheeignore"
    with pytest.raises(KeyError):
        resolve_bib_path("unknown", tmp_path)

    # Custom binder.yaml overrides every declared section cleanly
    cfg_file = tmp_path / PROJECT_CONFIG_REL_PATH
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        "schema_version: 1\n"
        "project:\n"
        "  title: Custom Book\n"
        "  books_dir: content\n"
        "  bibliography:\n"
        "    master: refs/main.bib\n"
        "    manifest: refs/seal.json\n"
        "    inbox: refs/queue.bib\n"
        "volumes:\n"
        "  vol1:\n"
        "    title: Custom Volume One\n"
        "    pdf: Custom-Vol1.pdf\n"
        "  vol2:\n"
        "    title: Custom Volume Two\n"
        "    pdf: Custom-Vol2.pdf\n"
        "paths:\n"
        "  lycheeignore: content/config/.lycheeignore\n",
        encoding="utf-8",
    )
    clear_project_config_cache()
    cfg = load_project_config(tmp_path)
    assert cfg.project_title == "Custom Book"
    assert resolve_books_dir(tmp_path) == tmp_path.resolve() / "content"
    assert resolve_volume_names(tmp_path) == ["vol1", "vol2"]
    assert resolve_volume_pdf("vol1", tmp_path) == "Custom-Vol1.pdf"
    assert resolve_volume_title("vol1", tmp_path) == "Custom Volume One"
    assert resolve_bib_path("master", tmp_path) == tmp_path.resolve() / "refs/main.bib"
    assert resolve_bib_path("manifest", tmp_path) == tmp_path.resolve() / "refs/seal.json"
    assert resolve_bib_path("inbox", tmp_path) == tmp_path.resolve() / "refs/queue.bib"
    assert resolve_lycheeignore_path(tmp_path) == tmp_path.resolve() / "content/config/.lycheeignore"
    clear_project_config_cache()


def test_config_manager_uses_resolved_books_dir_and_boundary_checks_project_paths(
    tmp_path: Path,
) -> None:
    from binder.cli.core.config import ConfigManager
    from binder.topics.selfcheck.project_file import faults

    clear_project_config_cache()
    (tmp_path / "content" / "config").mkdir(parents=True)
    cfg_file = tmp_path / PROJECT_CONFIG_REL_PATH
    cfg_file.parent.mkdir(parents=True)
    cfg_text = (
        "schema_version: 1\n"
        "project:\n"
        "  title: Custom Book\n"
        "  books_dir: content\n"
        "  bibliography:\n"
        "    master: refs/missing.bib\n"
        "    manifest: refs/missing.json\n"
        "paths: invalid-not-a-mapping\n"
    )
    cfg_file.write_text(cfg_text, encoding="utf-8")

    # ConfigManager resolves custom project.books_dir cleanly
    mgr = ConfigManager(tmp_path)
    assert mgr.book_dir == tmp_path.resolve() / "content"

    # The check of binder.yaml reads project.books_dir and project.bibliography.{master,manifest}
    by_msg = {finding.message: finding for _, finding in faults(tmp_path.resolve())}
    assert any("'paths' section" in m and v.line == 8 for m, v in by_msg.items())
    assert any("project.bibliography.master" in m and v.line == 6 for m, v in by_msg.items())
    assert any("project.bibliography.manifest" in m and v.line == 7 for m, v in by_msg.items())
    assert not any("project.books_dir" in m for m in by_msg)
    clear_project_config_cache()


@pytest.mark.parametrize(
    ("yaml_text", "match"),
    [
        ("paths:\n  rules_dir: books/config/binder/rules\n", "missing required 'schema_version'"),
        ("# empty config\n", "missing required 'schema_version'"),
        ("schema_version: 99\n", "unsupported schema_version=99"),
        ("schema_version: 0\n", "unsupported schema_version=0"),
        ('schema_version: "1"\n', "non-integer 'schema_version'"),
        ("schema_version: true\n", "non-integer 'schema_version'"),
        ("- not-a-mapping\n", "must be a YAML mapping"),
    ],
)
def test_load_project_config_rejects_invalid_schema_version(
    tmp_path: Path, yaml_text: str, match: str
) -> None:
    clear_project_config_cache()
    cfg_file = tmp_path / PROJECT_CONFIG_REL_PATH
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(yaml_text, encoding="utf-8")
    try:
        with pytest.raises(ValueError, match=match):
            load_project_config(tmp_path)
    finally:
        clear_project_config_cache()
