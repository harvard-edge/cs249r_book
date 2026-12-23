"""Read the word lists and rules in ``books/config/binder/rules``.

A list that a project does not have is empty. A file that cannot be parsed raises.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import yaml

from binder.cli.core.project_config import default_repo_root, resolve_rule_path


@lru_cache(maxsize=None)
def rule_data(filename: str) -> dict[str, Any]:
    """Return a YAML rule file as a dictionary."""
    path = resolve_rule_path(default_repo_root(), filename)
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.is_file() else {}


@lru_cache(maxsize=None)
def rule_terms(filename: str) -> frozenset[str]:
    """Return a text rule file as a set, one entry per line, without ``#`` comments."""
    path = resolve_rule_path(default_repo_root(), filename)
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return frozenset(line.split("#", 1)[0].strip() for line in lines) - {""}
