"""Bootstrap the standalone ``mlsys_taxonomy`` package from a source checkout."""

import sys
from importlib import import_module
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[3] / "taxonomy"


def _ensure_taxonomy_on_path() -> None:
    """Ensure the checkout's ``taxonomy/`` directory is on ``sys.path``."""
    source_str = str(_SOURCE)
    if source_str not in sys.path:
        sys.path.insert(0, source_str)


_ensure_taxonomy_on_path()


def book_commands():
    """Load the optional adapter only when a book command is requested."""
    _ensure_taxonomy_on_path()
    return import_module("mlsys_taxonomy.book.commands")
