r"""Every ``\part{key:...}`` names a part that exists.

Bad: ``\part{key:vol3_runtme}``. Good: ``\part{key:vol3_runtime}``, which is in
``books/vol3/parts/summaries.yml``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import yaml

from binder.topics.check import Check, Finding, Page

_PART = re.compile(r"\\part\{key:([^}]+)\}")


def find(page: Page) -> Iterator[Finding]:
    """Report keys that no volume's ``summaries.yml`` has."""
    used = [
        (number, match)
        for number, line in enumerate(page.lines, 1)
        for match in _PART.finditer(line)
    ]
    known = _known_keys(page.root) if used else set()
    for number, match in used:
        if _plain(match[1]) not in known:
            yield Finding(
                line=number,
                code="invalid_part_key",
                message=f"Part key '{match[1]}' not found in summaries.yml",
                context=match[0],
                suggestion=(
                    "Use a key from the volume's parts/summaries.yml, or add the part there."
                ),
            )


def _known_keys(books: Path) -> set[str]:
    files = [books / "parts" / "summaries.yml", *books.glob("vol*/parts/summaries.yml")]
    return {
        _plain(part["key"])
        for file in files
        if file.is_file()
        for part in yaml.safe_load(file.read_text(encoding="utf-8"))["parts"]
    }


def _plain(key: str) -> str:
    """Return a key as the build compares it: ``Main-Matter`` is ``mainmatter``."""
    return re.sub(r"[_-]", "", key.lower())


CHECK = Check(
    group="structure",
    name="parts",
    report_name="parts",
    description="Every \\part{key:...} is in summaries.yml",
    find=find,
    note="every \\part key is in summaries.yml",
)
