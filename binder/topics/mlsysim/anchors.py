"""MLSysIM still reproduces the published results that its paper compares against.

`mlsysim/paper/scripts/validate_anchors.py` runs the comparisons.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from binder.cli.core.process import run_python
from binder.topics.check import Check, Finding
from binder.topics.mlsysim.program import unexplained

_SCRIPT = "mlsysim/paper/scripts/validate_anchors.py"


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report the output of a failed comparison."""
    passed, output = run_python(root, str(root / _SCRIPT), folder="mlsysim")
    if not passed:
        yield unexplained(_SCRIPT, "paper_anchors", output)


CHECK = Check(
    group="registry",
    name="anchors",
    report_name="registry-anchors",
    description="Paper anchor validation",
    find_in_repo=find_in_repo,
    note="paper anchor validation",
)
