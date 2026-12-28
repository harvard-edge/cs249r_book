"""Commit hooks for the book run Binder, not scripts.

Bad::

    - id: book-check-units
      entry: python3 lint_units.py
      files: ^books/.*\\.qmd$

Good::

      entry: ./binder/binder check units

With one way to run a check, its errors look the same everywhere and it is easy to find. The
rule covers hooks written in this repository whose ``files:`` names ``books``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import yaml

from binder.topics.check import Check, Finding

CONFIG = ".pre-commit-config.yaml"
_BINDER = re.compile(r"\s*\.?/?binder\b")

# Hooks that may run something else, with the reason.
ALLOWED = {
    "taxonomy-check": "The taxonomy is a project of its own, with its own command.",
    "instructors-volume-maps-current": "It checks the Instructor Hub pages that quote the chapters.",
    "instructors-question-pages-current": "It checks the Instructor Hub pages that show the contracts, which Binder hands over.",
    "instructors-course-planner-current": "It checks the Instructor Hub's course planner data, which quotes the chapters.",
    "slides-lecture-lists-current": "It checks the Slides portal pages against canonical chapter order.",
    "slides-book-sections-current": "It checks the slides' copy of the book's section numbers.",
    "studysheets-contracts": "Study sheets are a top-level project under studysheets/.",
    "cross-surface-consistency": "It checks cross-project theme tokens and chapter slugs across books, studysheets, slides, and instructors.",
}


def faults(config: str) -> Iterator[Finding]:
    """Yield the hooks for the book that do not run Binder."""
    lines = config.splitlines()
    for repo in (yaml.safe_load(config) or {}).get("repos", []):
        for hook in repo.get("hooks", []) if repo.get("repo") == "local" else []:
            name, entry, files = (hook.get(key) or "" for key in ("id", "entry", "files"))
            if "books" not in files or _BINDER.match(entry) or name in ALLOWED:
                continue
            here = re.compile(rf"\s*-\s*id:\s*{re.escape(name)}\s*$")
            yield Finding(
                next((number for number, line in enumerate(lines, 1) if here.match(line)), 1),
                "BINDER-CANON-001",
                f"Hook '{name}' targets book content but its entry bypasses Binder: {entry!r}",
                f"files: {files}",
                "Make it a check in binder/topics and set the entry to `./binder/binder check "
                "<group>`. If it cannot be one, add it to ALLOWED in "
                "binder/topics/selfcheck/hooks.py with the reason.",
            )


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report the hooks for the book that do not run Binder."""
    config = root / CONFIG
    if not config.is_file():
        yield CONFIG, Finding(1, "BINDER-CANON-000", f"{CONFIG} not found at repo root.")
        return
    for finding in faults(config.read_text(encoding="utf-8")):
        yield CONFIG, finding


CHECK = Check(
    group="cli",
    name="binder-canonical",
    report_name="binder-canonical",
    description="Book-content hooks must route through Binder",
    find_in_repo=find_in_repo,
    note="book-content pre-commit hooks must dispatch through ./binder/binder",
)
