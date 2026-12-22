"""``binder/`` has the tool, and ``books/`` has everything about the book.

Someone should be able to use Binder for another book. So word lists, baselines, and data go in
``books/config/binder/``, and `project_file.py` checks the file that says where they are.

A second rule comes from mybinder.org. Its builder, repo2docker, takes any folder named
``binder/`` for its own, and reads files such as ``environment.yml`` there.

The last rule, in `private_names.py`, keeps private notes out of public files.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterator

from binder.cli.core.project_config import (
    _LEGACY_BASELINE_PATHS,
    _LEGACY_MANIFEST_PATHS,
    _LEGACY_RULE_PATHS,
)
from binder.topics.check import Check, Finding
from binder.topics.selfcheck import private_names, project_file

_DATA = {".json", ".yaml", ".yml", ".txt", ".csv", ".tsv", ".parquet"}
_NOT_SOURCE = {".git", "__pycache__", "node_modules", ".cache"}

# Data that belongs to the tool.
ALLOWED_DATA = {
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
}
REPO2DOCKER_FILES = (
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
OUTPUT_FOLDERS = ("binder/tools/audit/artifacts/", "binder/tools/audit/out/", "binder/.layout/")


def _tracked(root: Path) -> list[str] | None:
    """Return the files under ``binder/`` that git tracks, or None outside a repository."""
    if not (root / ".git").exists():
        return None
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "binder/"], cwd=root, capture_output=True, check=False
    )
    if listed.returncode != 0:
        return None
    return sorted(filter(None, os.fsdecode(listed.stdout).split("\0")))


def _on_disk(root: Path) -> list[str]:
    """Return the files under ``binder/``, without caches and installed packages."""
    files = (path for path in (root / "binder").rglob("*") if path.is_file())
    names = (path.relative_to(root) for path in files)
    return sorted(name.as_posix() for name in names if not _NOT_SOURCE.intersection(name.parts))


def _present(path: Path) -> bool:
    """Return True if there is something at *path*, even a broken link."""
    return path.exists() or path.is_symlink()


def _misplaced_data(files: list[str]) -> Iterator[tuple[str, Finding]]:
    for name in files:
        if Path(name).suffix.lower() in _DATA and name not in ALLOWED_DATA:
            yield (
                name,
                Finding(
                    1,
                    "BINDER-BOUND-001",
                    f"Unreviewed data file under binder/: {name!r}. "
                    "Book-owned rules, baselines, and datasets belong under books/.",
                    suggestion="Move it to books/config/binder/. If it belongs to the tool, add it "
                    "to ALLOWED_DATA in binder/topics/selfcheck/boundary.py.",
                ),
            )


def _old_places(root: Path) -> Iterator[tuple[str, Finding]]:
    old = {
        *_LEGACY_RULE_PATHS.values(),
        *_LEGACY_BASELINE_PATHS.values(),
        *_LEGACY_MANIFEST_PATHS.values(),
    }
    for name in sorted(path.as_posix() for path in old):
        if _present(root / name):
            message = f"{name!r} has moved to books/, but a file is still at the old place."
            suggestion = f"Remove {name} and keep the file in books/config/binder/ or books/."
            yield name, Finding(1, "BINDER-BOUND-002", message, suggestion=suggestion)


def _repo2docker(root: Path) -> Iterator[tuple[str, Finding]]:
    if _present(root / ".binder"):
        message = "repo2docker refuses a repository that has both binder/ and .binder/."
        suggestion = "Remove .binder and keep configuration in books/config/binder/."
        yield ".binder", Finding(1, "BINDER-BOUND-003", message, suggestion=suggestion)
    for name in (f"binder/{file}" for file in REPO2DOCKER_FILES):
        if _present(root / name):
            message = f"repo2docker would build from {name!r}, which is not meant for it."
            suggestion = f"Remove {name}, or move it to binder/tools/dependencies/."
            yield name, Finding(1, "BINDER-BOUND-003", message, suggestion=suggestion)


def _tracked_output(tracked: list[str]) -> Iterator[tuple[str, Finding]]:
    for name in tracked:
        if name.startswith(OUTPUT_FOLDERS):
            message = f"{name!r} is the output of a command, but git tracks it."
            suggestion = f"Run `git rm --cached {name}`."
            yield name, Finding(1, "BINDER-BOUND-004", message, suggestion=suggestion)


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report files that are on the wrong side, and what the two other files find."""
    root = root.resolve()
    tracked = _tracked(root)
    files = _on_disk(root) if tracked is None else tracked
    yield from _misplaced_data(files)
    yield from _old_places(root)
    yield from _repo2docker(root)
    yield from _tracked_output(tracked or [])
    yield from project_file.faults(root)
    yield from private_names.faults(root, files)


CHECK = Check(
    group="cli",
    name="boundary",
    report_name="binder-boundary",
    description="Verify binder/ contains no book data, legacy paths, or repo2docker collisions",
    find_in_repo=find_in_repo,
    note="verify binder/ contains no book data, legacy paths, or repo2docker collisions",
)
