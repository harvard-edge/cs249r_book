"""A built EPUB follows the EPUB standard.

`epubcheck <https://github.com/w3c/epubcheck>`_ is the official validator, and stores use it to
accept or refuse a book. Any error or warning fails this check. It needs Java and::

    pip install epubcheck       or: brew install epubcheck
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterator, Optional, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.epub.reader_support import inside

_SECONDS = 180
_SEVERITY = {"FATAL": "error", "ERROR": "error", "WARNING": "warning"}


def command() -> Optional[list[str]]:
    """Return how to run epubcheck here, or None if it is not installed.

    The Python package has a command too, but it cannot write JSON, so we run the Java program
    that it contains.
    """
    try:
        from epubcheck import const

        if Path(const.EPUBCHECK).is_file():
            return [const.JAVA or "java", "-jar", const.EPUBCHECK]
    except (ImportError, AttributeError):
        pass
    return ["epubcheck"] if shutil.which("epubcheck") else None


def faults(epub: Path) -> Iterator[tuple[str, Finding]]:
    """Yield epubcheck's errors and warnings, with the name of the file in the EPUB."""
    program = command()
    if program is None:
        message = "epubcheck is not installed, so nothing was checked."
        suggestion = "pip install epubcheck (needs Java), or brew install epubcheck"
        yield "", Finding(0, "epubcheck-missing", message, suggestion=suggestion)
        return
    try:
        run = subprocess.run(
            [*program, "--json", "-", str(epub)],
            capture_output=True,
            text=True,
            timeout=_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        yield "", Finding(0, "epubcheck-timeout", f"epubcheck timed out after {_SECONDS}s")
        return
    try:
        report = json.loads(run.stdout[run.stdout.index("{") :])  # a banner may come first
    except ValueError:
        message = f"epubcheck exited with code {run.returncode} and wrote no report."
        yield "", Finding(0, "epubcheck-invocation-error", message, run.stderr.strip()[:500])
        return
    found = list(_read(report))
    if run.returncode and not found:
        message = f"epubcheck exited with code {run.returncode} but reported no fault."
        found = [("", Finding(0, "epubcheck-invocation-error", message, run.stderr.strip()[:500]))]
    yield from found


def _read(report: dict) -> Iterator[tuple[str, Finding]]:
    """Yield one finding for each place in epubcheck's report."""
    for entry in report.get("messages") or []:
        kind = entry.get("severity", "").upper()
        if kind not in _SEVERITY:  # advice, such as USAGE
            continue
        for place in entry.get("locations") or [{}]:
            yield (
                place.get("path") or "",
                Finding(
                    max(int(place.get("line") or 0), 0),
                    entry.get("ID") or "UNKNOWN",
                    entry.get("message") or "",
                    "Some readers will not open the book." if kind == "FATAL" else "",
                    severity=_SEVERITY[kind],
                ),
            )


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report the errors and warnings in the built EPUBs."""
    for page in pages:
        yield from inside(page, faults(page.file))


CHECK = Check(
    group="epub",
    name="epubcheck",
    report_name="epubcheck",
    description="epubcheck, the official EPUB validator",
    find_across=find_across,
    suffix=".epub",
    binary=True,
    default=False,
)
