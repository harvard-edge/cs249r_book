"""Compressing a PDF changes neither its pages nor its links.

The build shrinks each PDF without loss. This runs the tests which show that, along with
those for the page layout, the saved log, and the list of figures. The build containers run
it, so these tests may not need `pdftotext`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from binder.cli.core.process import run_python
from binder.topics.check import Check, Finding

TESTS = (
    "binder/tests/test_pdf_compression.py",
    "binder/tests/test_pdf_layout_checks.py",
    "binder/tests/test_save_latex_log.py",
    "binder/tests/test_figure_list_export.py",
)


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report that the tests fail."""
    passed, output = run_python(root, "-m", "pytest", *TESTS, "-q")
    if not passed:
        message = "PDF compression preservation contract failed"
        yield TESTS[0], Finding(1, "BINDER-PDF-001", message, output[-8000:])


CHECK = Check(
    group="pdf",
    name="compression-contract",
    report_name="pdf-compression-contract",
    description="Lossless PDF compression preserves rendered pages and document navigation",
    find_in_repo=find_in_repo,
    note="lossless compression preserves rendered pages and document navigation; "
    "requires PyMuPDF and pytest",
    default=False,
)
