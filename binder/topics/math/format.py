"""Tidy numbers. Each function takes a page's text and returns the new text."""

from __future__ import annotations

from binder.topics.math.markdown import table_rows
from binder.topics.math.percent_in_tables import SPELLED_OUT


def percent_symbols(text: str) -> str:
    """Write ``50 percent`` as ``50%`` in pipe tables."""
    lines = text.splitlines(keepends=True)
    for i in table_rows(lines):
        lines[i] = SPELLED_OUT.sub(r"\1%", lines[i])
    return "".join(lines)
