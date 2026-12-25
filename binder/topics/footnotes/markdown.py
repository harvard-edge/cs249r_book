"""Footnote parsing and the structured ID allowlists in ``rules/footnote_allowlist.yaml``."""

from __future__ import annotations

from binder.cli.core.rule_files import rule_terms

ALLOWLIST_FILE = "footnote_allowlist.yaml"


def line_of_definition(text: str, footnote: str) -> int:
    """Return the first line that starts with ``[^footnote]:``, or 1 if none does."""
    return text.count("\n", 0, max(0, f"\n{text}".find(f"\n[^{footnote}]:"))) + 1


def allowed_lowercase_start_ids() -> frozenset[str]:
    """Return footnote IDs exempt from the leading-capitalization rule."""
    return rule_terms(ALLOWLIST_FILE, "lowercase_start_ok")


def allowed_legacy_slug_ids() -> frozenset[str]:
    """Return footnote IDs exempt from the 3-token slug-taxonomy rule."""
    return rule_terms(ALLOWLIST_FILE, "legacy_slug_ok") | rule_terms(
        ALLOWLIST_FILE, "lowercase_start_ok"
    )


def allowed_ids() -> frozenset[str]:
    """Backward-compatible union of allowed footnote IDs."""
    return allowed_lowercase_start_ids() | allowed_legacy_slug_ids()
