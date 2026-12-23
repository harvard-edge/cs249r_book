"""Footnote parsing and the ID allowlist shared by the checks in this topic."""

from __future__ import annotations

from binder.cli.core.rule_files import rule_terms

ALLOWLIST_FILE = "footnote_caps_allowlist.txt"


def line_of_definition(text: str, footnote: str) -> int:
    """Return the first line that starts with ``[^footnote]:``, or 1 if none does."""
    return text.count("\n", 0, max(0, f"\n{text}".find(f"\n[^{footnote}]:"))) + 1


def allowed_ids() -> frozenset[str]:
    """Return the IDs exempt from the capitalization and naming rules."""
    return rule_terms(ALLOWLIST_FILE)
