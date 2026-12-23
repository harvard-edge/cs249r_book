"""Test that all Python blocks across Volumes I, II, III, and IV execute cleanly."""

from pathlib import Path
import pytest
from binder.cli.core.cell_runner import first_failure

REPO_ROOT = Path(__file__).resolve().parents[3]
# Runs every chapter; leave it out with `-m "not slow"`.
pytestmark = pytest.mark.slow

BOOKS_DIR = REPO_ROOT / "books"
VOL_DIRS = [BOOKS_DIR / f"vol{i}" for i in range(1, 5)]


def get_qmd_files():
    files = []
    for vol_dir in VOL_DIRS:
        if vol_dir.exists():
            files.extend(sorted(vol_dir.glob("**/*.qmd")))
    return files


@pytest.mark.parametrize("qmd_path", get_qmd_files(), ids=lambda p: p.relative_to(BOOKS_DIR).as_posix())
def test_qmd_blocks_execute(qmd_path):
    """Verify that every python block in a book QMD file executes without error."""
    failure = first_failure(qmd_path, qmd_path.read_text(encoding="utf-8"))
    if failure:
        pytest.fail(f"{qmd_path.relative_to(BOOKS_DIR)} L{failure.line}: {failure.message}")
