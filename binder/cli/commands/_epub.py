"""Run the EPUB checks for ``binder check epub``, ``binder build epub`` and ``binder doctor``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Sequence

from binder.cli.core.github import annotate
from binder.cli.core.qmd import is_generated
from binder.cli.core.validation_types import ValidationRunResult
from binder.topics.check import Check, run_check
from binder.topics.epub import source
from binder.topics.epub.format import repaired


def _read(path: Path) -> str:
    """Return the text with its line endings as they are, so that a repair keeps them."""
    return path.read_bytes().decode("utf-8")


def _run(check: Check, files: Sequence[Path], root: Path) -> ValidationRunResult:
    def shown(path: Path) -> str:
        return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)

    return run_check(check, files, read_text=_read, display_path=shown)


def source_files(books: Path) -> list[Path]:
    """Return the figures, bibliographies, and chapters that go into the EPUBs."""
    return [
        file
        for file in sorted(books.rglob("*.*"))
        if file.suffix in source.SUFFIXES
        and file.is_file()
        and not is_generated(file, books)
        and (file.suffix != ".qmd" or file.parent != books)  # such as the site's 404 page
    ]


def check_sources(root: Path, *, fix: bool = False) -> ValidationRunResult:
    """Check the files that go into the EPUBs. With *fix*, repair them first."""
    files = source_files(root / "books")
    changed = [file for file in files if _repair(file)] if fix else []
    result = _run(source.CHECK, files, root)
    if fix:
        result = replace(result, description=f"{result.description}; repaired {len(changed)} files")
    return result


def _repair(file: Path) -> bool:
    """Repair one file and return whether it changed. Leave an unreadable one for the check."""
    try:
        before = _read(file)
    except UnicodeDecodeError:
        return False
    after = repaired(file.name, before)
    if after == before:
        return False
    file.write_bytes(after.encode("utf-8"))
    return True


def check_built(
    check: Check, epubs: Sequence[Path], root: Path, *, quiet: bool = False
) -> ValidationRunResult:
    """Run one check on built EPUBs. On GitHub, show its findings on the run's page.

    *quiet* leaves that out, for output that must contain only JSON.
    """
    result = _run(check, epubs, root)
    if not quiet:
        for issue in result.issues:
            file = issue.file.split("!", 1)[0]  # GitHub cannot point inside an EPUB
            annotate(file, issue.line, issue.code, issue.message, issue.severity)
    return result
