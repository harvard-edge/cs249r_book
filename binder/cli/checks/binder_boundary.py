"""Boundary guardrail ensuring ``binder/`` stays book-compiler code free of book data.

This powers::

    ./binder/binder check cli --scope boundary

Enforces six fast (<50 ms) invariants separating the Binder compiler under
``binder/`` from book-owned configuration, rules, baselines, and data under
``books/``:

  (a) Every tracked (or on-disk when outside git) data file under ``binder/``
      with suffix in ``.json``, ``.yaml``, ``.yml``, ``.txt``, ``.csv``,
      ``.tsv``, or ``.parquet`` must be in ``ALLOWED_BINDER_DATA_FILES``.
  (b) None of the pre-migration legacy paths in ``project_config.py``
      (``_LEGACY_RULE_PATHS``, ``_LEGACY_BASELINE_PATHS``,
      ``_LEGACY_MANIFEST_PATHS``) exist on disk.
  (c) ``repo2docker`` coexistence guard: ``<repo>/.binder`` does not exist,
      and no competing ``repo2docker`` configuration file exists directly
      under ``binder/``.
  (d) No git-tracked files live under ``binder/tools/audit/artifacts/``,
      ``binder/tools/audit/out/``, or ``binder/.layout/``.
  (e) ``books/config/binder/binder.yaml`` declares a supported integer
      ``schema_version``, and every path declared under ``paths:`` (plus
      ``project.books_dir`` and ``project.bibliography.{master,manifest,inbox}``
      when declared) is repo-relative, stays inside the repository root, and
      exists on disk.
  (f) Public privacy guard under ``binder/``: tracked text files under
      ``binder/`` (excluding self-referential guard/test modules) contain no
      references to private AI configuration paths or instruction files.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import yaml

from binder.cli.core.project_config import (
    PROJECT_CONFIG_REL_PATH,
    SUPPORTED_SCHEMA_VERSIONS,
    _LEGACY_BASELINE_PATHS,
    _LEGACY_MANIFEST_PATHS,
    _LEGACY_RULE_PATHS,
)


DATA_FILE_SUFFIXES: frozenset[str] = frozenset({
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".csv",
    ".tsv",
    ".parquet",
})

ALLOWED_BINDER_DATA_FILES: frozenset[str] = frozenset({
    "binder/cli/data/check_catalog.yaml",
    "binder/requirements.txt",
    "binder/tools/dependencies/requirements.txt",
    "binder/tools/dependencies/requirements.lock.txt",
    "binder/tools/audits/svg_glyph_outlines.json",
    "binder/topics/notation/katex_builtins.json",
    "binder/tools/notation/package.json",
    "binder/tools/notation/package-lock.json",
    "binder/vscode-ext/package.json",
    "binder/vscode-ext/package-lock.json",
    "binder/vscode-ext/tsconfig.json",
})

REPO2DOCKER_CONFLICT_FILES: tuple[str, ...] = (
    "environment.yml",
    "Dockerfile",
    "apt.txt",
    "runtime.txt",
    "start",
    "Pipfile",
    "Pipfile.lock",
    "install.R",
    "setup.py",
    "pyproject.toml",
    "Project.toml",
    "default.nix",
)

FORBIDDEN_TRACKED_PREFIXES: tuple[str, ...] = (
    "binder/tools/audit/artifacts/",
    "binder/tools/audit/out/",
    "binder/.layout/",
)

_WALK_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    "__pycache__",
    "node_modules",
    ".cache",
})

PRIVACY_FORBIDDEN_TOKENS: tuple[str, ...] = (
    ".claude",
    ".aiconfigs",
    "AIConfigs",
    "book-prose-merged.md",
    "CLAUDE.md",
    "AGENTS.md",
    "GEMINI.md",
)

_PRIVACY_FORBIDDEN_RE = re.compile(
    "|".join(re.escape(tok) for tok in PRIVACY_FORBIDDEN_TOKENS),
    re.IGNORECASE,
)

PRIVACY_SCAN_EXCLUDED_FILES: frozenset[str] = frozenset({
    "binder/cli/checks/binder_boundary.py",
    "binder/tests/test_binder_boundary.py",
    "binder/tests/test_monorepo_boundaries.py",
})

_BINARY_SKIP_SUFFIXES: frozenset[str] = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".webp",
    ".pdf",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
    ".zip",
    ".gz",
    ".tar",
    ".pyc",
    ".so",
    ".dylib",
    ".vsix",
})


@dataclass(frozen=True)
class Violation:
    """One Binder/book boundary or repo2docker coexistence violation."""

    file: str
    line: int
    code: str
    message: str
    context: str = ""
    suggestion: str = ""


def _git_tracked_binder_files(repo_root: Path) -> list[str] | None:
    """Return sorted POSIX paths git-tracked under ``binder/``, or ``None`` if not in git."""
    if not (repo_root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--", "binder/"],
            cwd=repo_root,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    entries = [
        entry
        for entry in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0")
        if entry
    ]
    return sorted(entries)


def _walk_binder_files(repo_root: Path) -> list[str]:
    """Return sorted repo-relative POSIX paths under ``binder/`` from the filesystem."""
    binder_dir = repo_root / "binder"
    if not binder_dir.is_dir():
        return []
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(binder_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in _WALK_SKIP_DIRS)
        base = Path(dirpath)
        for fname in sorted(filenames):
            rel = (base / fname).relative_to(repo_root).as_posix()
            found.append(rel)
    return found


def _yaml_key_line(
    raw_lines: list[str],
    key: str,
    section: str = "paths",
    subsection: str | None = None,
) -> int:
    """Return 1-based line number of *key* under top-level *section* (optionally *subsection*), or 1."""
    section_re = re.compile(rf"^{re.escape(section)}\s*:")
    sub_re = re.compile(rf"^\s+{re.escape(subsection)}\s*:") if subsection else None
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*:")
    in_section = False
    in_sub = subsection is None
    sub_indent = -1
    for idx, line in enumerate(raw_lines, start=1):
        if section_re.match(line):
            if key == section and subsection is None:
                return idx
            in_section = True
            in_sub = subsection is None
            sub_indent = -1
            continue
        if in_section:
            if line and not line[0].isspace() and not line.lstrip().startswith("#"):
                in_section = False
                in_sub = False
                continue
            if subsection is not None:
                stripped = line.lstrip()
                if not stripped or stripped.startswith("#"):
                    continue
                indent = len(line) - len(stripped)
                if sub_re is not None and sub_re.match(line):
                    if key == subsection:
                        return idx
                    in_sub = True
                    sub_indent = indent
                    continue
                if in_sub and indent <= sub_indent:
                    in_sub = False
            if in_sub and pattern.match(line):
                return idx
    return 1


def _path_present(path: Path) -> bool:
    """Return True if *path* exists on disk or is a symlink (even broken)."""
    return path.exists() or path.is_symlink()


def run_boundary_with_count(repo_root: Path) -> Tuple[List[Violation], int]:
    """Validate all six Binder boundary invariants and return ``(violations, checked_count)``."""
    root = Path(repo_root).resolve()
    violations: List[Violation] = []
    checked = 0

    tracked = _git_tracked_binder_files(root)
    is_git = tracked is not None
    binder_files = tracked if is_git else _walk_binder_files(root)
    checked += len(binder_files)

    # (a) No unreviewed data files under binder/
    for rel in binder_files:
        if Path(rel).suffix.lower() in DATA_FILE_SUFFIXES:
            if rel not in ALLOWED_BINDER_DATA_FILES:
                violations.append(
                    Violation(
                        file=rel,
                        line=1,
                        code="BINDER-BOUND-001",
                        message=(
                            f"Unreviewed data file under binder/: {rel!r}. "
                            "Book-owned rules, baselines, and datasets belong under books/."
                        ),
                        context=rel,
                        suggestion=(
                            "Move book configuration/data under books/config/binder/ or books/, "
                            "or add compiler-owned metadata to "
                            "ALLOWED_BINDER_DATA_FILES in binder/cli/checks/binder_boundary.py."
                        ),
                    )
                )

    # (b) No legacy migrated rule, baseline, or manifest paths remain on disk
    legacy_paths = sorted(
        {
            *_LEGACY_RULE_PATHS.values(),
            *_LEGACY_BASELINE_PATHS.values(),
            *_LEGACY_MANIFEST_PATHS.values(),
        }
    )
    checked += len(legacy_paths)
    for rel_path in legacy_paths:
        if _path_present(root / rel_path):
            rel_str = rel_path.as_posix()
            violations.append(
                Violation(
                    file=rel_str,
                    line=1,
                    code="BINDER-BOUND-002",
                    message=(
                        f"Legacy pre-migration path exists on disk: {rel_str!r}. "
                        "Canonical book rules, baselines, and manifests live under books/."
                    ),
                    context=rel_str,
                    suggestion=(
                        f"Remove {rel_str} and keep only the canonical file under "
                        "books/config/binder/ or books/."
                    ),
                )
            )

    # (c) repo2docker coexistence guard
    dot_binder = root / ".binder"
    checked += 1
    if _path_present(dot_binder):
        violations.append(
            Violation(
                file=".binder",
                line=1,
                code="BINDER-BOUND-003",
                message=(
                    "Root '.binder' path exists; '.binder/' is reserved by mybinder.org "
                    "repo2docker and collides with Binder's coexistence contract."
                ),
                context=".binder",
                suggestion=(
                    "Remove '.binder' and place book configuration under "
                    "books/config/binder/."
                ),
            )
        )

    binder_dir = root / "binder"
    checked += len(REPO2DOCKER_CONFLICT_FILES)
    for fname in REPO2DOCKER_CONFLICT_FILES:
        candidate = binder_dir / fname
        if _path_present(candidate):
            rel_str = f"binder/{fname}"
            violations.append(
                Violation(
                    file=rel_str,
                    line=1,
                    code="BINDER-BOUND-003",
                    message=(
                        f"Competing repo2docker configuration file exists directly under "
                        f"binder/: {rel_str!r}."
                    ),
                    context=rel_str,
                    suggestion=(
                        f"Remove {rel_str} or move dependency specifications under "
                        "binder/tools/dependencies/ so repo2docker does not treat "
                        "binder/ as a conflicting build root."
                    ),
                )
            )

    # (d) No git-tracked scratch/audit output artifacts under forbidden prefixes
    if is_git:
        for rel in binder_files:
            for prefix in FORBIDDEN_TRACKED_PREFIXES:
                if rel.startswith(prefix):
                    violations.append(
                        Violation(
                            file=rel,
                            line=1,
                            code="BINDER-BOUND-004",
                            message=(
                                f"Git-tracked artifact under forbidden directory "
                                f"{prefix!r}: {rel!r}."
                            ),
                            context=rel,
                            suggestion=(
                                f"Remove {rel} from git (`git rm --cached {rel}`) and keep "
                                f"{prefix} untracked."
                            ),
                        )
                    )
                    break

    # (e) Validate schema_version and declared paths in books/config/binder/binder.yaml
    cfg_path = root / PROJECT_CONFIG_REL_PATH
    cfg_rel = PROJECT_CONFIG_REL_PATH.as_posix()
    if cfg_path.is_file():
        checked += 1
        raw_text = cfg_path.read_text(encoding="utf-8")
        raw_lines = raw_text.splitlines()
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        yaml_valid = True
        try:
            loaded = yaml.load(raw_text, Loader=loader)
        except yaml.YAMLError as exc:
            yaml_valid = False
            violations.append(
                Violation(
                    file=cfg_rel,
                    line=1,
                    code="BINDER-BOUND-005",
                    message=f"Could not parse {cfg_rel}: {exc}",
                    context=cfg_rel,
                    suggestion=f"Fix YAML syntax in {cfg_rel}.",
                )
            )
            loaded = {}

        if yaml_valid and loaded is None:
            data: object = {}
        else:
            data = loaded

        if yaml_valid and not isinstance(data, dict):
            violations.append(
                Violation(
                    file=cfg_rel,
                    line=1,
                    code="BINDER-BOUND-005",
                    message=f"{cfg_rel} must be a YAML mapping (got {type(data).__name__}).",
                    context=cfg_rel,
                    suggestion=f"Declare top-level keys (including schema_version: 1) in {cfg_rel}.",
                )
            )
            yaml_valid = False

        if yaml_valid and isinstance(data, dict):
            checked += 1
            raw_version = data.get("schema_version")
            version_line = _yaml_key_line(raw_lines, "schema_version", section="schema_version")
            if raw_version is None:
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=version_line,
                        code="BINDER-BOUND-005",
                        message=(
                            f"{cfg_rel} is missing required 'schema_version' "
                            f"(supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})."
                        ),
                        context="schema_version:",
                        suggestion=f"Add 'schema_version: 1' to {cfg_rel}.",
                    )
                )
            elif isinstance(raw_version, bool) or not isinstance(raw_version, int):
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=version_line,
                        code="BINDER-BOUND-005",
                        message=(
                            f"Invalid 'schema_version' in {cfg_rel}: expected integer in "
                            f"{sorted(SUPPORTED_SCHEMA_VERSIONS)}, got {raw_version!r}."
                        ),
                        context=f"schema_version: {raw_version!r}",
                        suggestion=f"Set 'schema_version: 1' in {cfg_rel}.",
                    )
                )
            elif raw_version not in SUPPORTED_SCHEMA_VERSIONS:
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=version_line,
                        code="BINDER-BOUND-005",
                        message=(
                            f"Unsupported 'schema_version' in {cfg_rel}: {raw_version!r} "
                            f"(supported: {sorted(SUPPORTED_SCHEMA_VERSIONS)})."
                        ),
                        context=f"schema_version: {raw_version!r}",
                        suggestion=(
                            f"Set 'schema_version' to a supported version "
                            f"({sorted(SUPPORTED_SCHEMA_VERSIONS)}) in {cfg_rel}."
                        ),
                    )
                )

        def _check_declared_path(label: str, raw_val: object, line_no: int) -> None:
            nonlocal checked
            checked += 1
            if not isinstance(raw_val, str) or not raw_val.strip():
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=line_no,
                        code="BINDER-BOUND-005",
                        message=f"Declared path '{label}' in {cfg_rel} is empty or not a string.",
                        context=f"{label}: {raw_val!r}",
                        suggestion=f"Set '{label}' to an existing repo-relative path or remove it from {cfg_rel}.",
                    )
                )
                return
            declared = raw_val.strip()
            declared_path = Path(declared)
            if declared_path.is_absolute():
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=line_no,
                        code="BINDER-BOUND-005",
                        message=(
                            f"Path '{label}' declared in {cfg_rel} must be repo-relative, "
                            f"not absolute: {declared!r}."
                        ),
                        context=f"{label}: {declared}",
                        suggestion=f"Replace '{label}' in {cfg_rel} with a repo-relative path.",
                    )
                )
                return
            target = root / declared_path
            try:
                resolved_target = target.resolve()
            except (OSError, RuntimeError):
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=line_no,
                        code="BINDER-BOUND-005",
                        message=(
                            f"Path '{label}' declared in {cfg_rel} could not be resolved: "
                            f"{declared!r}."
                        ),
                        context=f"{label}: {declared}",
                        suggestion=f"Replace '{label}' in {cfg_rel} with a valid repo-relative path.",
                    )
                )
                return
            if not resolved_target.is_relative_to(root.resolve()):
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=line_no,
                        code="BINDER-BOUND-005",
                        message=(
                            f"Path '{label}' declared in {cfg_rel} escapes the repository "
                            f"root via parent-directory traversal or symlink: {declared!r}."
                        ),
                        context=f"{label}: {declared}",
                        suggestion=f"Keep '{label}' inside the repository root in {cfg_rel}.",
                    )
                )
                return
            if not target.exists():
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=line_no,
                        code="BINDER-BOUND-005",
                        message=(
                            f"Path '{label}' declared in {cfg_rel} does not exist on disk: "
                            f"{declared!r}."
                        ),
                        context=f"{label}: {declared}",
                        suggestion=(
                            f"Create {declared}, fix the path in {cfg_rel}, or remove the "
                            f"unused '{label}' entry."
                        ),
                    )
                )

        paths_section = data.get("paths") if yaml_valid and isinstance(data, dict) else None
        if paths_section is not None and not isinstance(paths_section, dict):
            violations.append(
                Violation(
                    file=cfg_rel,
                    line=_yaml_key_line(raw_lines, "paths"),
                    code="BINDER-BOUND-005",
                    message=f"'paths' section in {cfg_rel} must be a YAML mapping.",
                    context="paths:",
                    suggestion=f"Declare 'paths:' as a key-to-relative-path mapping in {cfg_rel}.",
                )
            )
        elif isinstance(paths_section, dict):
            for key, raw_val in paths_section.items():
                _check_declared_path(str(key), raw_val, _yaml_key_line(raw_lines, str(key)))

        project_section = data.get("project") if yaml_valid and isinstance(data, dict) else None
        if project_section is not None and not isinstance(project_section, dict):
            violations.append(
                Violation(
                    file=cfg_rel,
                    line=_yaml_key_line(raw_lines, "project", section="project"),
                    code="BINDER-BOUND-005",
                    message=f"'project' section in {cfg_rel} must be a YAML mapping.",
                    context="project:",
                    suggestion=f"Declare 'project:' as a YAML mapping in {cfg_rel}.",
                )
            )
        elif isinstance(project_section, dict):
            if "books_dir" in project_section:
                _check_declared_path(
                    "project.books_dir",
                    project_section.get("books_dir"),
                    _yaml_key_line(raw_lines, "books_dir", section="project"),
                )
            bib_section = project_section.get("bibliography")
            if bib_section is not None and not isinstance(bib_section, dict):
                violations.append(
                    Violation(
                        file=cfg_rel,
                        line=_yaml_key_line(
                            raw_lines, "bibliography", section="project", subsection="bibliography"
                        ),
                        code="BINDER-BOUND-005",
                        message=f"'project.bibliography' section in {cfg_rel} must be a YAML mapping.",
                        context="bibliography:",
                        suggestion=f"Declare 'project.bibliography:' as a key-to-path mapping in {cfg_rel}.",
                    )
                )
            elif isinstance(bib_section, dict):
                for bib_key in ("master", "manifest", "inbox"):
                    if bib_key in bib_section:
                        _check_declared_path(
                            f"project.bibliography.{bib_key}",
                            bib_section.get(bib_key),
                            _yaml_key_line(
                                raw_lines, bib_key, section="project", subsection="bibliography"
                            ),
                        )
    elif (root / "books" / "config").is_dir():
        checked += 1
        violations.append(
            Violation(
                file=cfg_rel,
                line=1,
                code="BINDER-BOUND-005",
                message=f"Expected project config at {cfg_rel} was not found.",
                context=cfg_rel,
                suggestion=f"Restore {cfg_rel} so Binder can resolve book-owned paths.",
            )
        )

    # (f) Public privacy guard: no private AI configuration references under binder/
    for rel in binder_files:
        if rel in PRIVACY_SCAN_EXCLUDED_FILES:
            continue
        if Path(rel).suffix.lower() in _BINARY_SKIP_SUFFIXES:
            continue
        full_path = root / rel
        if not full_path.is_file():
            continue
        try:
            raw_bytes = full_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes:
            continue
        checked += 1
        text = raw_bytes.decode("utf-8", errors="replace")
        if not _PRIVACY_FORBIDDEN_RE.search(text):
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            match = _PRIVACY_FORBIDDEN_RE.search(line)
            if match:
                violations.append(
                    Violation(
                        file=rel,
                        line=line_no,
                        code="BINDER-BOUND-006",
                        message=(
                            f"Private AI configuration reference ({match.group(0)!r}) "
                            f"in public Binder file {rel!r}."
                        ),
                        context=line.strip()[:120],
                        suggestion=(
                            "Remove references to private AI configuration paths/files "
                            "(.claude/, AIConfigs, .aiconfigs, book-prose-merged.md, "
                            "CLAUDE.md, AGENTS.md, GEMINI.md) from tracked files under binder/."
                        ),
                    )
                )

    return violations, max(checked, 1)


def run_boundary(repo_root: Path) -> List[Violation]:
    """Return a Violation for every Binder boundary invariant failure."""
    violations, _ = run_boundary_with_count(repo_root)
    return violations
