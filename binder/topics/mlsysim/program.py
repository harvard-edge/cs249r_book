"""Run the programs and tests that the checks in this topic rely on."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterator, Sequence

from binder.topics.check import Finding

_FAILED = re.compile(r"(?:FAILED|ERROR) (\S+?)(?:::(\S+))?(?: - (.*))?")


def run(root: Path, *arguments: str, folder: str = ".") -> tuple[bool, str]:
    """Run ``python3 <arguments>`` in a folder of the repository; return (passed, output)."""
    path = os.pathsep.join(filter(None, [str(root / "mlsysim"), os.environ.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, *arguments],
        cwd=root / folder,
        env=os.environ | {"PYTHONPATH": path, "COLUMNS": "200"},
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode == 0, f"{done.stdout}\n{done.stderr}".strip()


def unexplained(script: str, code: str, output: str) -> tuple[str, Finding]:
    """Describe a program that failed without saying why in the form its check reads."""
    message = output[-500:] or "failed without any output"
    return script, Finding(0, code, message, suggestion=f"Rerun: python3 {script}")


def failing_tests(root: Path, tests: Sequence[str], code: str) -> Iterator[tuple[str, Finding]]:
    """Run pytest files under ``mlsysim/``, and yield (file, finding) for each that fails."""
    arguments = ("-m", "pytest", *tests, "-q", "-rfE", "--tb=no", "-o", "addopts=")
    passed, output = run(root, *arguments, folder="mlsysim")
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
