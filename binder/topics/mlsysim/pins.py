"""Numbers typed where Python cannot run still match their source.

Quizzes, alt text, SVG artwork, TeX, and app code cannot display a computed value. Each such
number is pinned in a ``*_pins.yml`` file to the MLSysIM value or cell it repeats.
`binder/tools/audit/registry_pins.py` compares them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from binder.cli.core.process import run_python
from binder.topics.check import Check, Finding
from binder.topics.mlsysim.program import unexplained

_SCRIPT = "binder/tools/audit/registry_pins.py"


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report pins whose number or quoted text no longer matches."""
    passed, output = run_python(root, _SCRIPT, "--check")
    if passed:
        return
    failures = [line[2:] for line in output.splitlines() if line.startswith("✗ ")]
    for failure in failures:
        path, _, message = failure.partition(": ")
        yield path, Finding(0, "registry_pin", message)
    if not failures:
        yield unexplained(_SCRIPT, "registry_pin", output)


CHECK = Check(
    group="registry",
    name="pins",
    report_name="registry-pins",
    description="Pinned hand-typed numbers vs their source",
    find_in_repo=find_in_repo,
    note="hand-typed numbers in quizzes/alt text/tex still match their source (2026-12-17)",
)
