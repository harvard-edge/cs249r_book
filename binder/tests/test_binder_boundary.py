"""Unit tests for binder.cli.checks.binder_boundary (6 boundary invariants + CLI wiring)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from binder.cli.checks.binder_boundary import (
    ALLOWED_BINDER_DATA_FILES,
    FORBIDDEN_TRACKED_PREFIXES,
    PRIVACY_FORBIDDEN_TOKENS,
    PRIVACY_SCAN_EXCLUDED_FILES,
    REPO2DOCKER_CONFLICT_FILES,
    run_boundary,
)
from binder.cli.commands._pdf_checks import scan_build_log
from binder.cli.commands.validate import ValidateCommand
from binder.cli.core.project_config import (
    PROJECT_CONFIG_REL_PATH,
    clear_project_config_cache,
    default_repo_root,
)


def _make_clean_fixture(tmp_path: Path, *, init_git: bool = False) -> Path:
    """Create a minimal repo layout satisfying all five Binder boundary invariants."""
    (tmp_path / "binder" / "cli" / "data").mkdir(parents=True)
    (tmp_path / "binder" / "cli" / "data" / "check_catalog.yaml").write_text(
        "groups: {}\n", encoding="utf-8"
    )
    (tmp_path / "binder" / "requirements.txt").write_text("pyyaml\n", encoding="utf-8")

    rules_dir = tmp_path / "books" / "config" / "binder" / "rules"
    baselines_dir = tmp_path / "books" / "config" / "binder" / "baselines"
    rules_dir.mkdir(parents=True)
    baselines_dir.mkdir(parents=True)
    lychee = tmp_path / "books" / "config" / ".lycheeignore"
    lychee.write_text("# ignore\n", encoding="utf-8")
    epoch = tmp_path / "books" / "vol2" / "15_sustainable_ai" / "data" / "epoch_sustainability_manifest.json"
    epoch.parent.mkdir(parents=True)
    epoch.write_text("{}\n", encoding="utf-8")

    cfg_path = tmp_path / PROJECT_CONFIG_REL_PATH
    cfg_path.write_text(
        "schema_version: 1\n"
        "paths:\n"
        "  rules_dir: books/config/binder/rules\n"
        "  baselines_dir: books/config/binder/baselines\n"
        "  lycheeignore: books/config/.lycheeignore\n"
        "  epoch_sustainability_manifest: books/vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json\n",
        encoding="utf-8",
    )

    if init_git:
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
        subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    return tmp_path


# ---------------------------------------------------------------------------
# Live repository & clean fixtures
# ---------------------------------------------------------------------------


def test_boundary_passes_on_live_repo() -> None:
    repo = default_repo_root()
    violations = run_boundary(repo)
    assert violations == [], "\n".join(f"{v.code} {v.file}: {v.message}" for v in violations)


def test_boundary_passes_on_clean_non_git_and_git_fixtures(tmp_path: Path) -> None:
    non_git = _make_clean_fixture(tmp_path / "plain", init_git=False)
    assert run_boundary(non_git) == []

    git_repo = _make_clean_fixture(tmp_path / "git_repo", init_git=True)
    assert run_boundary(git_repo) == []


# ---------------------------------------------------------------------------
# Invariant (a): Only allowlisted data files under binder/
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "binder/cli/data/unexpected.yaml",
        "binder/cli/data/unexpected.yml",
        "binder/cli/data/unexpected.json",
        "binder/cli/data/notes.txt",
        "binder/tools/table.csv",
        "binder/tools/table.tsv",
        "binder/tools/table.parquet",
    ],
)
def test_invariant_a_flags_unreviewed_data_files_filesystem(
    tmp_path: Path, rel_path: str
) -> None:
    repo = _make_clean_fixture(tmp_path)
    bad = repo / rel_path
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("data\n", encoding="utf-8")

    violations = run_boundary(repo)
    assert any(v.code == "BINDER-BOUND-001" and v.file == rel_path for v in violations)


def test_invariant_a_allows_reviewed_files_and_skips_walk_ignored_dirs(tmp_path: Path) -> None:
    repo = _make_clean_fixture(tmp_path)
    for rel in ALLOWED_BINDER_DATA_FILES:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}\n" if rel.endswith(".json") else "ok\n", encoding="utf-8")

    # Files inside node_modules / __pycache__ / .cache are skipped in non-git walk
    for ignored in (
        "binder/vscode-ext/node_modules/pkg/package.json",
        "binder/cli/__pycache__/meta.json",
        "binder/.cache/state.yaml",
    ):
        p = repo / ignored
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}\n", encoding="utf-8")

    assert run_boundary(repo) == []


def test_invariant_a_checks_git_tracked_files_in_git_repo(tmp_path: Path) -> None:
    repo = _make_clean_fixture(tmp_path, init_git=True)

    # Untracked local scratch data file in git repo does not trigger (a)
    untracked = repo / "binder" / "scratch_local.json"
    untracked.write_text("{}\n", encoding="utf-8")
    assert run_boundary(repo) == []

    # Tracking it immediately fails invariant (a)
    subprocess.run(["git", "add", "binder/scratch_local.json"], cwd=repo, check=True)
    violations = run_boundary(repo)
    assert any(
        v.code == "BINDER-BOUND-001" and v.file == "binder/scratch_local.json"
        for v in violations
    )


# ---------------------------------------------------------------------------
# Invariant (b): No legacy pre-migration paths on disk
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "legacy_rel",
    [
        "binder/cli/data/abbreviations.yaml",
        "binder/tools/audit/accepted_fps.json",
        "binder/config/linting/.lycheeignore",
        "binder/tools/audits/epoch_sustainability_manifest.json",
    ],
)
def test_invariant_b_flags_legacy_paths_on_disk(tmp_path: Path, legacy_rel: str) -> None:
    repo = _make_clean_fixture(tmp_path, init_git=True)
    legacy = repo / legacy_rel
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text("{}\n", encoding="utf-8")

    violations = run_boundary(repo)
    assert any(v.code == "BINDER-BOUND-002" and v.file == legacy_rel for v in violations)


# ---------------------------------------------------------------------------
# Invariant (c): repo2docker coexistence guard
# ---------------------------------------------------------------------------


def test_invariant_c_flags_root_dot_binder_directory(tmp_path: Path) -> None:
    repo = _make_clean_fixture(tmp_path)
    (repo / ".binder").mkdir()

    violations = run_boundary(repo)
    assert any(v.code == "BINDER-BOUND-003" and v.file == ".binder" for v in violations)


@pytest.mark.parametrize("filename", REPO2DOCKER_CONFLICT_FILES)
def test_invariant_c_flags_competing_repo2docker_files_in_binder(
    tmp_path: Path, filename: str
) -> None:
    repo = _make_clean_fixture(tmp_path)
    (repo / "binder" / filename).write_text("# competing config\n", encoding="utf-8")

    violations = run_boundary(repo)
    assert any(
        v.code == "BINDER-BOUND-003" and v.file == f"binder/{filename}"
        for v in violations
    )


# ---------------------------------------------------------------------------
# Invariant (d): No git-tracked files under forbidden scratch/output prefixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefix", FORBIDDEN_TRACKED_PREFIXES)
def test_invariant_d_flags_git_tracked_forbidden_artifacts(
    tmp_path: Path, prefix: str
) -> None:
    repo = _make_clean_fixture(tmp_path, init_git=True)
    artifact = repo / f"{prefix}sample.log"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("build output\n", encoding="utf-8")

    # Untracked runtime artifact is permitted
    assert run_boundary(repo) == []

    # Git-tracked artifact fails invariant (d)
    subprocess.run(["git", "add", f"{prefix}sample.log"], cwd=repo, check=True)
    violations = run_boundary(repo)
    assert any(
        v.code == "BINDER-BOUND-004" and v.file == f"{prefix}sample.log"
        for v in violations
    )


# ---------------------------------------------------------------------------
# Invariant (e): Every path under paths: in books/config/binder/binder.yaml exists
# ---------------------------------------------------------------------------


def test_invariant_e_flags_missing_declared_path_in_binder_yaml(tmp_path: Path) -> None:
    clear_project_config_cache()
    repo = _make_clean_fixture(tmp_path)
    cfg = repo / PROJECT_CONFIG_REL_PATH
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + "  stale_manifest: books/does/not/exist.json\n",
        encoding="utf-8",
    )

    violations = run_boundary(repo)
    bound_e = [v for v in violations if v.code == "BINDER-BOUND-005"]
    assert len(bound_e) == 1
    assert "stale_manifest" in bound_e[0].message
    assert bound_e[0].line > 1
    clear_project_config_cache()


def test_invariant_e_flags_missing_binder_yaml_when_books_config_exists(tmp_path: Path) -> None:
    repo = _make_clean_fixture(tmp_path)
    (repo / PROJECT_CONFIG_REL_PATH).unlink()

    violations = run_boundary(repo)
    assert any(
        v.code == "BINDER-BOUND-005" and v.file == PROJECT_CONFIG_REL_PATH.as_posix()
        for v in violations
    )


@pytest.mark.parametrize(
    ("header", "expected_substr"),
    [
        ("", "missing required 'schema_version'"),
        ("schema_version: 99\n", "Unsupported 'schema_version'"),
        ('schema_version: "1"\n', "Invalid 'schema_version'"),
        ("schema_version: true\n", "Invalid 'schema_version'"),
    ],
)
def test_invariant_e_validates_schema_version(
    tmp_path: Path, header: str, expected_substr: str
) -> None:
    repo = _make_clean_fixture(tmp_path)
    cfg = repo / PROJECT_CONFIG_REL_PATH
    cfg.write_text(
        header
        + "paths:\n"
        + "  rules_dir: books/config/binder/rules\n"
        + "  baselines_dir: books/config/binder/baselines\n"
        + "  lycheeignore: books/config/.lycheeignore\n"
        + "  epoch_sustainability_manifest: books/vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json\n",
        encoding="utf-8",
    )

    violations = run_boundary(repo)
    bound_e = [v for v in violations if v.code == "BINDER-BOUND-005"]
    assert any(expected_substr in v.message for v in bound_e)


def test_invariant_e_checks_bibliography_inbox_positive_and_negative(tmp_path: Path) -> None:
    repo = _make_clean_fixture(tmp_path)
    (repo / "bibs").mkdir()
    (repo / "bibs" / "references.bib").write_text("", encoding="utf-8")
    (repo / "bibs" / "manifest.json").write_text("{}\n", encoding="utf-8")
    (repo / "bibs" / "inbox.bib").write_text("", encoding="utf-8")

    cfg = repo / PROJECT_CONFIG_REL_PATH
    base_cfg = cfg.read_text(encoding="utf-8")
    cfg.write_text(
        base_cfg
        + "project:\n"
        + "  books_dir: books\n"
        + "  bibliography:\n"
        + "    master: bibs/references.bib\n"
        + "    manifest: bibs/manifest.json\n"
        + "    inbox: bibs/inbox.bib\n",
        encoding="utf-8",
    )
    assert run_boundary(repo) == []

    # Removing inbox triggers BINDER-BOUND-005 specifically for project.bibliography.inbox
    (repo / "bibs" / "inbox.bib").unlink()
    violations = run_boundary(repo)
    bound_e = [v for v in violations if v.code == "BINDER-BOUND-005"]
    assert len(bound_e) == 1
    assert "project.bibliography.inbox" in bound_e[0].message


def test_invariant_e_rejects_absolute_parent_traversal_and_symlink_escape(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("outside\n", encoding="utf-8")

    repo = _make_clean_fixture(tmp_path / "repo")
    symlink_escape = repo / "books" / "escape_link.txt"
    symlink_escape.symlink_to(outside)

    cfg = repo / PROJECT_CONFIG_REL_PATH
    cfg.write_text(
        "schema_version: 1\n"
        "project:\n"
        "  books_dir: ../outside_books\n"
        "  bibliography:\n"
        f"    inbox: {outside.resolve()}\n"
        "paths:\n"
        "  rules_dir: books/config/binder/rules\n"
        "  baselines_dir: books/config/binder/baselines\n"
        "  lycheeignore: ../outside_secret.txt\n"
        "  epoch_sustainability_manifest: books/escape_link.txt\n",
        encoding="utf-8",
    )

    violations = run_boundary(repo)
    bound_e = [v for v in violations if v.code == "BINDER-BOUND-005"]
    msgs = [v.message for v in bound_e]
    assert any("project.books_dir" in m and "escapes" in m for m in msgs)
    assert any("project.bibliography.inbox" in m and "not absolute" in m for m in msgs)
    assert any("lycheeignore" in m and "escapes" in m for m in msgs)
    assert any("epoch_sustainability_manifest" in m and "escapes" in m for m in msgs)


# ---------------------------------------------------------------------------
# Invariant (f): Public privacy guard under binder/ (BINDER-BOUND-006)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("token", PRIVACY_FORBIDDEN_TOKENS)
def test_invariant_f_flags_private_ai_config_references(
    tmp_path: Path, token: str
) -> None:
    repo = _make_clean_fixture(tmp_path)
    leaked = repo / "binder" / "cli" / "leaked_module.py"
    leaked.write_text(
        '"""Module docstring."""\n'
        "VALUE = 1\n"
        f"# See {token} for private notes\n",
        encoding="utf-8",
    )

    violations = run_boundary(repo)
    bound_f = [v for v in violations if v.code == "BINDER-BOUND-006"]
    assert len(bound_f) == 1
    assert bound_f[0].file == "binder/cli/leaked_module.py"
    assert bound_f[0].line == 3


def test_invariant_f_respects_git_tracking_exclusions_and_binary_files(
    tmp_path: Path,
) -> None:
    repo = _make_clean_fixture(tmp_path, init_git=True)

    # Untracked local scratch file is not scanned in a git repo
    untracked = repo / "binder" / "scratch_note.py"
    untracked.write_text("# .claude/rules/private.md\n", encoding="utf-8")
    assert run_boundary(repo) == []

    # Self-excluded guard/test modules may name the patterns they ban
    for excl in PRIVACY_SCAN_EXCLUDED_FILES:
        p = repo / excl
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('# Guards against .claude/ and AIConfigs and CLAUDE.md\n', encoding="utf-8")
    # Binary files (NUL bytes or binary suffix) are skipped cleanly
    binary_file = repo / "binder" / "icon.png"
    binary_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00.claude/AIConfigs")
    subprocess.run(["git", "add", *PRIVACY_SCAN_EXCLUDED_FILES, "binder/icon.png"], cwd=repo, check=True)
    assert run_boundary(repo) == []

    # Tracking a leaked text file immediately fails BINDER-BOUND-006
    subprocess.run(["git", "add", "binder/scratch_note.py"], cwd=repo, check=True)
    violations = run_boundary(repo)
    assert any(
        v.code == "BINDER-BOUND-006" and v.file == "binder/scratch_note.py" and v.line == 1
        for v in violations
    )


# ---------------------------------------------------------------------------
# CLI wiring & 4-volume support regression checks
# ---------------------------------------------------------------------------


def test_validate_command_cli_boundary_scope_end_to_end(tmp_path: Path, capsys) -> None:
    repo = _make_clean_fixture(tmp_path)
    cmd = ValidateCommand(SimpleNamespace(root_dir=repo, book_dir=repo / "books"), None)

    ok = cmd.run(["cli", "--scope", "boundary", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert ok is True
    assert payload["runs"][0]["name"] == "binder-boundary"
    assert payload["runs"][0]["passed"] is True

    (repo / ".binder").mkdir()
    ok_bad = cmd.run(["cli", "--scope", "boundary", "--json"])
    payload_bad = json.loads(capsys.readouterr().out)
    assert ok_bad is False
    assert any(
        i["code"] == "BINDER-BOUND-003" for i in payload_bad["runs"][0]["issues"]
    )


def test_pdf_scan_build_log_maps_vol3_and_vol4_chapters(tmp_path: Path) -> None:
    log_path = tmp_path / "latex-build.log"
    tex_path = tmp_path / "Machine-Learning-Systems-Vol3.tex"
    tex_path.write_text(
        "\\includegraphics{vol3/06_long_term_memory/images/png/cover_memory.png}\n"
        "line 2\n"
        "line 3\n",
        encoding="utf-8",
    )
    log_path.write_text(
        "Overfull \\hbox (42.5pt too wide) in paragraph at lines 2--3\n",
        encoding="utf-8",
    )

    issues = scan_build_log(log_path)
    overfull = [i for i in issues if i.code == "overfull-hbox"]
    assert len(overfull) == 1
    assert "06_long_term_memory" in overfull[0].message
