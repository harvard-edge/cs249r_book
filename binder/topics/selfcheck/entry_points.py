"""The files that a build generates from each volume's index are correct.

Quarto needs ``books/index.qmd`` and ``books/_quarto.yml``, so each build generates them for one
volume. This runs the tests which show that includes still resolve, that the generated file
names its source, and that a build of some chapters puts everything back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from binder.cli.core.process import run_python
from binder.topics.check import Check, Finding

TESTS = ("binder/tests/core/test_volume_index.py", "binder/tests/cli/test_selective_volume_build.py")


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report that the tests fail."""
    passed, output = run_python(root, "-m", "pytest", *TESTS, "-q")
    if not passed:
        message = "Volume entry-point regression checks failed"
        yield TESTS[0], Finding(1, "BINDER-INDEX-001", message, output[-8000:])


CHECK = Check(
    group="cli",
    name="volume-entrypoints",
    report_name="volume-entrypoints",
    description="Canonical volume entry points and relative includes",
    find_in_repo=find_in_repo,
    note="canonical entry-point copies preserve includes, provenance, and selective-build state",
)
