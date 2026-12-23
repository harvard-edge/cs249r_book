"""Describe the failures of the programs and tests that this topic's checks run."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator, Sequence

from binder.cli.core.process import run_python
from binder.topics.check import Finding

_FAILED = re.compile(r"(?:FAILED|ERROR) (\S+?)(?:::(\S+))?(?: - (.*))?")


def unexplained(script: str, code: str, output: str) -> tuple[str, Finding]:
    """Describe a program that failed without saying why in the form its check reads."""
    message = output[-500:] or "failed without any output"
    return script, Finding(0, code, message, suggestion=f"Rerun: python3 {script}")


def failing_tests(root: Path, tests: Sequence[str], code: str) -> Iterator[tuple[str, Finding]]:
    """Run pytest files under ``mlsysim/``, and yield (file, finding) for each that fails."""
    arguments = ("-m", "pytest", *tests, "-q", "-rfE", "--tb=no", "-o", "addopts=")
    passed, output = run_python(root, *arguments, folder="mlsysim")
    if passed:
        return
    rerun = f"cd mlsysim && python3 -m pytest {' '.join(tests)}"
    failures = [match for line in output.splitlines() if (match := _FAILED.fullmatch(line))]
    for file, test, reason in (match.groups() for match in failures):
        path = os.path.normpath(os.path.join("mlsysim", file))
        message = f"{test or 'the file'}: {reason or 'failed'}"
        yield path, Finding(0, code, message, suggestion=f"Rerun: {rerun}")
    if not failures:
        yield "mlsysim", Finding(0, code, output[-500:], suggestion=f"Rerun: {rerun}")
