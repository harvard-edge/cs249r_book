"""Numbered callouts: their label prefixes, and the noun that prose puts before each number.

``\\ref{nbk-x}`` prints only a number, so prose writes "napkin math \\ref{nbk-x}".
"""

from __future__ import annotations

from binder.cli.core.callout_blocks import BLOCKS_FILE, callout_nouns, numbered_prefixes

def __getattr__(name: str):
    if name == "NOUNS":
        return callout_nouns()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def prefixes() -> tuple[str, ...]:
    """Return the label prefixes in the book's configuration, longest first."""
    return numbered_prefixes()
