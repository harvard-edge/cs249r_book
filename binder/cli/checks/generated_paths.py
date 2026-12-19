"""Recognize generated trees that source checks must never scan.

Re-exports ``GENERATED_DIRS`` and ``is_generated`` from ``binder.cli.core.qmd``
so every check and core module shares one canonical definition.
"""

from __future__ import annotations

try:
    from ..core.qmd import GENERATED_DIRS, is_generated
except ImportError:
    try:
        from core.qmd import GENERATED_DIRS, is_generated
    except ImportError:
        from binder.cli.core.qmd import GENERATED_DIRS, is_generated

__all__ = ["GENERATED_DIRS", "is_generated"]
