"""Public files do not name the private notes and settings of the authors' AI assistants.

This is part of ``check cli --scope boundary``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, Sequence

from binder.topics.check import Finding

NAMES = (
    ".claude",
    ".aiconfigs",
    "AIConfigs",
    "book-prose-merged.md",
    "CLAUDE.md",
    "AGENTS.md",
    "GEMINI.md",
)
_NAMED = re.compile("|".join(map(re.escape, NAMES)), re.I)

# This file and the tests that name what is banned.
EXEMPT = (
    "binder/topics/selfcheck/private_names.py",
    "binder/tests/topics/selfcheck/test_boundary.py",
    "binder/tests/repo/test_monorepo_boundaries.py",
)


def faults(root: Path, files: Sequence[str]) -> Iterator[tuple[str, Finding]]:
    """Yield the lines that name something private."""
    for name in files:
        path = root / name
        if name in EXEMPT or not path.is_file():
            continue
        content = path.read_bytes()
        if b"\0" in content:  # an image or a font
            continue
        for number, line in enumerate(content.decode("utf-8", "replace").splitlines(), 1):
            found = _NAMED.search(line)
            if found:
                message = f"Private AI configuration reference ({found[0]!r}) in a public file."
                suggestion = "Remove the reference, or say what the reader needs to know here."
                context = line.strip()[:120]
                yield name, Finding(number, "BINDER-BOUND-006", message, context, suggestion)
