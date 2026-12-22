"""Read the entries of a ``.bib`` file, and find the bibliography a chapter cites."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from binder.cli.core.bib_parser import Entry, parse_bib
from binder.cli.core.project_config import default_repo_root, resolve_baseline_path
from binder.topics.check import Page

BIBLIOGRAPHY = "references.bib"
_KEY = re.compile(r"^@\w+\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)


@lru_cache(maxsize=8)
def _parsed(text: str) -> tuple[Entry, ...]:
    return tuple(parse_bib(text)[0])


def entries(page: Page) -> tuple[Entry, ...]:
    """Return the entries of a ``.bib`` page. Raises ValueError if it cannot be parsed."""
    return _parsed(page.text)


def label(entry: Entry) -> str:
    """Return the entry as its first line shows it: ``@article{key}``."""
    return f"@{entry.entry_type}{{{entry.key}}}"


def field(entry: Entry, name: str) -> str:
    """Return the text of a field, or an empty string."""
    found = entry.get(name)
    return found.value.strip() if found else ""


def repo_root(page: Page) -> Path:
    """Return the repository a page belongs to. Paths start at ``books/`` or at the repository."""
    return page.root.parent if page.root.name == "books" else page.root


def cited_keys(chapter: Page) -> set[str]:
    """Return every key in the bibliography a chapter cites, or an empty set if it is missing."""
    path = chapter.root / BIBLIOGRAPHY
    return set(_KEY.findall(path.read_text(encoding="utf-8"))) if path.is_file() else set()


@lru_cache(maxsize=None)
def _accepted(baseline: str) -> frozenset[tuple[str, str, str]]:
    path = resolve_baseline_path(default_repo_root(), baseline)
    if not path.is_file():
        return frozenset()
    allowed = json.loads(path.read_text(encoding="utf-8"))["allowed"]
    return frozenset((item["file"], item["key"], item["rule"]) for item in allowed)


def accepted(page: Page, baseline: str) -> set[tuple[str, str]]:
    """Return the (key, rule) pairs a baseline forgives in this file."""
    if page.file is None:
        return set()
    file = page.file.resolve()  # books/references.bib is a link to bibs/references.bib
    root = repo_root(page).resolve()
    name = file.relative_to(root).as_posix() if file.is_relative_to(root) else str(file)
    return {(key, rule) for path, key, rule in _accepted(baseline) if path == name}
