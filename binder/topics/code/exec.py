"""Every Python cell runs.

The cells of a page run in order and share one namespace, as they do in Quarto. A cell fails
on any error, including a ``check()`` that no longer holds. The rest of the page is then
skipped, because later cells use what the failed one defines.
"""

from __future__ import annotations

from typing import Iterator

from binder.cli.core.cell_runner import first_failure
from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Run the page's cells and report the first that fails."""
    if failure := first_failure(page.file, page.text):
        yield Finding(
            line=failure.line,
            code="python_exec_error",
            message=failure.message,
            context=failure.context,
        )


CHECK = Check(
    group="code",
    name="exec",
    report_name="exec",
    description="Python cells run without errors",
    find=find,
    note="execute all {python} cells to verify zero runtime errors",
)
