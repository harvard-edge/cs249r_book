"""The appendix tables of assumptions run against the current registry.

`binder/tools/audit/generate_appendix_constants.py` runs their cells, and can also rewrite
the interconnect table.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from binder.cli.core.process import run_python
from binder.topics.check import Check, Finding
from binder.topics.mlsysim.program import unexplained

_SCRIPT = "binder/tools/audit/generate_appendix_constants.py"
_BAD_FIELD = re.compile(r"SPEC ERROR: (.*)")
_BAD_CELL = re.compile(r"\s*FAIL ([^:]+):(.*)")


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report table cells that fail, and interconnect fields that do not resolve."""
    passed, output = run_python(root, _SCRIPT, "--verify")
    if passed:
        return
    explained = False
    for line in output.splitlines():
        if match := _BAD_FIELD.fullmatch(line):
            yield _SCRIPT, Finding(0, "appendix_interconnect", match[1])
        elif match := _BAD_CELL.fullmatch(line):
            yield match[1], Finding(0, "appendix_lego", match[2].strip())
        else:
            continue
        explained = True
    if not explained:
        yield unexplained(_SCRIPT, "appendix_lego", output)


CHECK = Check(
    group="registry",
    name="appendix",
    report_name="registry-appendix",
    description="Appendix LEGO verify against live registry",
    find_in_repo=find_in_repo,
    note="appendix LEGO cells exec against live registry",
)
