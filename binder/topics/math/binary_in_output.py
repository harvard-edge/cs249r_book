"""Only ``fmt_memory_capacity`` takes a binary unit.

Bad: ``fmt_memory(size, unit=GiB)``, which prints "13 GiB".
Good: ``fmt_memory(size, unit=GB)``, or ``fmt_memory_capacity(size, unit=GiB)`` for
hardware whose maker sells 80 GiB as "80 GB".
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

_ALLOWED = "fmt_memory_capacity"
_CALL = re.compile(r"\b(fmt_[a-z_]+)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)")
_BINARY_UNIT = re.compile(r"(?<![\w.])(?:GiB|MiB|KiB|TiB)(?!\w)")


def find(page: Page) -> Iterator[Finding]:
    """Report other formatters that take a binary unit."""
    for number, line in enumerate(page.lines, 1):
        for call in _CALL.finditer(line):
            unit = _BINARY_UNIT.search(call[2])
            if unit and call[1] != _ALLOWED:
                yield Finding(
                    line=number,
                    code="binary_unit_in_output",
                    message=_message(call[1], unit[0], unit[0].replace("i", "")),
                    context=call[0][:100],
                )


def _message(formatter: str, unit: str, decimal: str) -> str:
    """Explain the two ways to fix a call."""
    return (
        f"{formatter}(...{unit}...) renders the binary unit '{unit}' into prose, which "
        "prose-craft.md forbids. FIX — pick one: (a) if this is a COMPUTED SIZE, use the "
        f"decimal unit: replace `{unit}` with `{decimal}` (the magnitude changes; re-check any "
        "sentence that adds or subtracts it); (b) if this is a HARDWARE CAPACITY that vendors "
        "brand in decimal (an '80 GB' A100 holding 80 GiB), use "
        f"`{_ALLOWED}(<value>, unit={unit})`, which keeps the binary magnitude and prints "
        f"'{decimal}'. Do NOT mix the two in one sentence: a branded capacity minus a decimal "
        "size does not add up."
    )


CHECK = Check(
    group="units",
    name="binary-in-output",
    report_name="binary-units-in-output",
    description="Only fmt_memory_capacity may take a binary unit; others leak GiB/MiB into prose",
    find=find,
    note=(
        "only fmt_memory_capacity may take a binary unit; every other fmt_* leaks "
        "GiB/MiB/KiB/TiB into rendered prose"
    ),
)
