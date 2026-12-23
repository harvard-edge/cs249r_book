r"""No LaTeX is visible on the pages of the built site.

The other math checks read the source and know only the mistakes we have seen. This one
builds every volume and looks for commands that reached the reader, such as ``\times``
printed as text, so it also finds the ones we have not. Each volume takes about nine
minutes. It cannot see math that is typeset only in the browser, as in algorithms.

`binder/tools/audit/math_render/audit_math_rendering.py` does the work, and can also be run on
one chapter. It leaves its report in ``audit-math-report.md``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterator

from binder.cli.core.process import run_python
from binder.topics.check import Check, Finding

_SCRIPT = "binder/tools/audit/math_render/audit_math_rendering.py"
_REPORT = "audit-math-report.json"


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report visible LaTeX, and chapters that were not checked."""
    _, output = run_python(root, _SCRIPT, "--report", _REPORT)
    if "Reports written:" not in output:  # an older report may still be there
        yield _SCRIPT, _failed(output)
        return
    for chapter in json.loads((root / _REPORT).read_text(encoding="utf-8")):
        path = chapter["qmd_path"]
        if chapter["error"]:
            yield path, _failed(chapter["error"])
        counts = Counter((leak["pattern"], leak["match"]) for leak in chapter["leaks"])
        for leak in chapter["leaks"]:
            if count := counts.pop((leak["pattern"], leak["match"]), 0):
                times = f", {count} times" if count > 1 else ""
                message = f"readers see {leak['match']!r} as text ({leak['pattern']}{times})"
                yield path, Finding(0, "render_audit_leaks", message, leak["context"])


def _failed(output: str) -> Finding:
    """Describe a chapter that could not be checked."""
    message = f"not checked: {' '.join(output.split())[-300:] or 'no output'}"
    return Finding(0, "render_audit_failed", message)


CHECK = Check(
    group="math",
    name="render-audit",
    report_name="render-audit",
    description="Visible LaTeX on the built pages of every chapter",
    find_in_repo=find_in_repo,
    default=False,
)
