"""No Python errors or layout instructions are printed in the book.

Bad::

    NameError: name 'latency_ms' is not defined
    Roofline position[-25mm] depends on the workload.

``[-25mm]`` moves a margin note. It is printed when the filter that reads it did not run.

This is part of ``check pdf --scope verify``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterator

from binder.topics.check import Finding
from binder.topics.pdf.built import counted

_PYTHON = re.compile(
    r"Traceback \(most recent call last\)|NameError:|AttributeError:|ModuleNotFoundError:|"
    r"Error rendering|UserWarning:",
    re.I,
)
_OFFSET = re.compile(r"\[(?:[+-]?\d+(?:\.\d+)?)mm\]")
CODES = ("python-traceback", "layout-offset-leak")


def faults(text: str) -> Iterator[Finding]:
    """Yield what was meant for a program and reached the reader."""
    if _PYTHON.search(text):
        yield Finding(1, "python-traceback", "Python error/traceback text leaked into PDF output")
    for found, count in sorted(Counter(_OFFSET.findall(text)).items()):
        message = f"{found} appears in PDF text (margin offset marker rendered literally)"
        yield counted("layout-offset-leak", message, count)
