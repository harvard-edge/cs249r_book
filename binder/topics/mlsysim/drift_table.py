"""The table that finds hand-typed copies of MLSysIM values holds the current values.

The table is in `binder/tools/audit/audit_mlsysim_drift.py`. It once listed the B200's
sparse rates as dense ones, and nothing compared it with the registry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from binder.cli.core.process import run_python
from binder.topics.check import Check, Finding
from binder.topics.mlsysim.program import unexplained

_SCRIPT = "binder/tools/audit/audit_mlsysim_drift.py"


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report the rows that differ from the registry."""
    passed, output = run_python(root, _SCRIPT, "--verify-table")
    if passed:
        return
    rows = [line[2:] for line in output.splitlines() if line.startswith("✗ ")]
    for row in rows:
        yield _SCRIPT, Finding(0, "drift_table", row)
    if not rows:
        yield unexplained(_SCRIPT, "drift_table", output)


CHECK = Check(
    group="registry",
    name="drift-table",
    report_name="registry-drift-table",
    description="Drift-tool canonical table vs live registry",
    find_in_repo=find_in_repo,
    note="drift tool CANONICAL rows match the live registry (2026-12-17)",
)
