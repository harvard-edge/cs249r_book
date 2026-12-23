"""The chapters that ``binder info`` reads."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional

from binder.cli.core.qmd import iter_qmd_files


def read_text(path: Path) -> Optional[str]:
    """Return *path*'s text, or None after warning on stderr that it was skipped.

    The warning goes to stderr so CSV and JSON output on stdout stay clean.
    """
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"binder info: skipped unreadable {path}: {exc}", file=sys.stderr)
        return None


def collect_qmd_files(root: Path | List[Path]) -> List[Path]:
    """Collect sorted, non-generated ``.qmd`` files across one or more roots."""
    roots = [root] if isinstance(root, Path) else list(root)
    files: List[Path] = []
    seen: set[Path] = set()
    for r in roots:
        for p in iter_qmd_files(r):
            if p not in seen:
                seen.add(p)
                files.append(p)
    return sorted(files)


def chapter_name(path: Path) -> str:
    """Extract a human-readable chapter name from a QMD file."""
    content = read_text(path)
    if content is None:
        return path.stem
    # Skip YAML front matter
    if content.startswith("---"):
        end = content.find("---", 3)
        if end != -1:
            content = content[end + 3 :]
    m = re.search(r"^#\s+([^{\n]+)", content, re.MULTILINE)
    if m:
        return m.group(1).strip()
    return path.stem.replace("_", " ").title()
