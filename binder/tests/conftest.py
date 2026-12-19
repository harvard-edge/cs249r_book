"""Shared pytest configuration and lightweight fixtures for Binder tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BINDER_DIR = REPO_ROOT / "binder"
BINDER_CLI_DIR = BINDER_DIR / "cli"
MLSYSIM_DIR = REPO_ROOT / "mlsysim"
TAXONOMY_DIR = REPO_ROOT / "taxonomy"


def _ensure_import_paths() -> None:
    """Ensure repo root, Binder, MLSysIM, and Taxonomy packages are importable."""
    # Insert in reverse priority order so earlier entries take precedence when
    # tests run without pyproject.toml's pythonpath (e.g. from a subdirectory).
    for path in reversed((MLSYSIM_DIR, REPO_ROOT, BINDER_DIR, BINDER_CLI_DIR, TAXONOMY_DIR)):
        path_str = str(path)
        if path.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)


_ensure_import_paths()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the absolute path to the repository root."""
    return REPO_ROOT


@pytest.fixture
def tmp_book_dir(tmp_path: Path) -> Path:
    """Create a minimal isolated ``books/`` workspace under ``tmp_path``."""
    books_dir = tmp_path / "books"
    (books_dir / "config").mkdir(parents=True)
    (books_dir / "vol1").mkdir(parents=True)
    return books_dir
