"""Run the book adapter while preserving the existing Binder CLI contract."""

from pathlib import Path

from binder.cli.core._taxonomy import book_commands


def run(root: Path, args: list[str]) -> bool:
    """Forward the selected volume, checks, and build request to the taxonomy CLI.

    Running bare ``binder concepts`` (or ``binder concepts help``) prints usage
    help and returns ``True`` (exit 0) for consistency with other command groups.
    """
    if not args or args == ["help"]:
        return book_commands().run(root, ["--help"])
    return book_commands().run(root, args)
