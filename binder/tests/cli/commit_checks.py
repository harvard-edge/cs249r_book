"""Run the commit checks on a small repository, for the tests in this folder."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from binder.cli.commands.validate import ValidateCommand


def validate_command(repo_root: Path, book_dir: Path | None = None) -> ValidateCommand:
    bdir = book_dir if book_dir is not None else repo_root / "books"
    return ValidateCommand(SimpleNamespace(root_dir=repo_root, book_dir=bdir), None)


def run_precommit(
    repo_root: Path,
    capsys,
    *args: str,
    book_dir: Path | None = None,
) -> tuple[bool, dict]:
    cmd = validate_command(repo_root, book_dir=book_dir)
    ok = cmd.run(["pre-commit", *args, "--json"])
    out = capsys.readouterr().out
    return ok, json.loads(out)


def by_name_of(summary: dict) -> dict[str, dict]:
    return {r["name"]: r for r in summary["runs"]}
