"""Numbered callouts: their label prefixes, and the noun that prose puts before each number.

``\\ref{nbk-x}`` prints only a number, so prose writes "napkin math \\ref{nbk-x}".
"""

from __future__ import annotations

from binder.cli.core.callout_blocks import BLOCKS_FILE, callout_nouns, numbered_prefixes

NOUNS = callout_nouns()


def prefixes() -> tuple[str, ...]:
    """Return the label prefixes in the book's configuration, longest first."""
    return numbered_prefixes()
