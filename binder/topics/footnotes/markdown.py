"""Footnote parsing and the ID allowlist shared by the checks in this topic."""

from __future__ import annotations

from functools import lru_cache

from binder.cli.core.project_config import default_repo_root, resolve_rule_path

ALLOWLIST_FILE = "footnote_caps_allowlist.txt"


def line_of_definition(text: str, footnote: str) -> int:
    """Return the first line that starts with ``[^footnote]:``, or 1 if none does."""
    return text.count("\n", 0, max(0, f"\n{text}".find(f"\n[^{footnote}]:"))) + 1


@lru_cache(maxsize=1)
def allowed_ids() -> frozenset[str]:
    """Return the IDs exempt from the capitalization and naming rules."""
    path = resolve_rule_path(default_repo_root(), ALLOWLIST_FILE)
    if not path.exists():
        return frozenset()
    lines = path.read_text(encoding="utf-8").splitlines()
    return frozenset(line.split("#", 1)[0].strip() for line in lines) - {""}
