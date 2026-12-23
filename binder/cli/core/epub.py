"""Find built EPUB files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional


def newest_epubs(books: Path, volumes: Optional[Iterable[str]] = None) -> list[Path]:
    """Return the newest EPUB of each volume that has one, or of *volumes* only."""
    built = books / "_build"
    if volumes is None:
        folders = sorted(built.glob("epub-vol*"))
    else:
        folders = [built / f"epub-{volume}" for volume in volumes]
    found = [
        sorted(folder.glob("*.epub"), key=lambda file: file.stat().st_mtime) for folder in folders
    ]
    return [files[-1] for files in found if files]
