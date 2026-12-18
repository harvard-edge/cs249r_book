"""Run the book adapter while preserving the existing Binder CLI contract."""

from pathlib import Path

from ..core._taxonomy import book_commands


def run(root: Path, args: list[str]) -> bool:
    """Forward the selected volume, checks and build request unchanged."""
    return book_commands().run(root, args)
