"""Keep legacy Binder Python imports pointing at the independent package.

Binder runs directly from a checkout. Load exactly one copy of the engine
even for callers using different historical names for the CLI package.
"""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

_SOURCE = Path(__file__).resolve().parents[3] / "taxonomy"
if str(_SOURCE) not in sys.path:
    sys.path.insert(0, str(_SOURCE))


def expose(name: str, module: str) -> ModuleType:
    """Alias a pre-extraction module, preserving types and module state."""
    sys.modules[name] = import_module(f"mlsys_taxonomy.{module}")
    return sys.modules[name]


def book_commands():
    """Load the optional adapter only when a book command is requested."""
    return import_module("mlsys_taxonomy.book.commands")
