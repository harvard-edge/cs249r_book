"""Shared pytest configuration for standalone and monorepo taxonomy test runs."""

from __future__ import annotations

import sys
from pathlib import Path

TAXONOMY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TAXONOMY_DIR.parent

# Always make ``mlsys_taxonomy`` importable from the taxonomy checkout itself,
# even when pytest is invoked from ``taxonomy/`` or a renamed standalone copy.
if str(TAXONOMY_DIR) not in sys.path:
    sys.path.insert(0, str(TAXONOMY_DIR))

# True only when running inside a full MLSysBook monorepo checkout (not a
# standalone book-free copy created by taxonomy-build.yml without ``src/book``).
HAS_BOOK_REPO = (
    (TAXONOMY_DIR / "src" / "book").is_dir()
    and (REPO_ROOT / "books").is_dir()
    and (REPO_ROOT / "binder").is_dir()
)

if HAS_BOOK_REPO and str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

# Test modules that exercise the optional book adapter or monorepo consumers
# (books/, binder/tools/audit/, site/scripts/, staffml/). In a standalone
# book-free copy, skip collecting them so ``pytest tests`` runs the full
# standalone vocabulary, framework, ledger, editorial, and review suite cleanly.
_MONOREPO_ONLY_TESTS = frozenset({
    "test_concept_coverage.py",
    "test_curriculum.py",
    "test_curriculum_resources.py",
    "test_learner_concept_graph.py",
    "test_linkml_schema.py",
    "test_taxonomy_agreement.py",
    "test_taxonomy_coverage.py",
    "test_taxonomy_evaluation_reconstruction.py",
    "test_taxonomy_inventory.py",
    "test_taxonomy_skos.py",
    "test_taxonomy_snapshot.py",
    "test_taxonomy_warrant.py",
})


def pytest_ignore_collect(collection_path: Path, config) -> bool:
    """Skip monorepo-only test modules when running in a standalone taxonomy copy."""
    if not HAS_BOOK_REPO and collection_path.name in _MONOREPO_ONLY_TESTS:
        return True
    return False
