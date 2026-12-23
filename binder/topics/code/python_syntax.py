"""Every Python cell compiles.

This takes well under a second for the whole book, and it names the exact line. `exec.py`
runs the cells, which is slower.
"""

from __future__ import annotations

import warnings
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import cells


def find(page: Page) -> Iterator[Finding]:
    """Report cells with a syntax error."""
    for cell in cells(page):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compile(cell.source, page.path, "exec")
        except SyntaxError as exc:
            yield Finding(
                line=cell.line + (exc.lineno or 1),
                code="python_syntax",
                message=f"Python syntax error: {exc.msg}",
                context=(exc.text or "").strip()[:120],
                suggestion=(
                    "Fix the cell so it compiles; ./binder/binder check code --scope exec "
                    "--path <file> also runs it."
                ),
            )


CHECK = Check(
    group="refs",
    name="python-syntax",
    report_name="python-syntax",
    description="Validate Python code block syntax (compile check)",
    find=find,
)
