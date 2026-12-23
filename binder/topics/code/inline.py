"""Every inline reference names something that a cell on the page defines.

Bad, when no cell defines ``TrainingCost``:

    Training costs `{python} TrainingCost.total_str`.

`inline_order.py` checks that the definition comes first.
``--check-patterns`` also reports references that Quarto cannot fill in, and expressions
that belong in a cell.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Iterator, Mapping

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import cells
from binder.topics.code.inline_python import lines_in_grid_tables

_REFERENCE = re.compile(r"`\{python\}\s+(\w+(?:\.\w+)?)`")
_IN_OPTION = re.compile(r"#\|\s*(?:fig-cap|tbl-cap|lst-cap|fig-alt):\s*.*`\{python\}")
_FSTRING = re.compile(r"`\{python\}\s*f\"[^`]+`")
_CALL = re.compile(r"`\{python\}\s*\w+\([^`]+\)`")


def find(page: Page) -> Iterator[Finding]:
    """Report references to names that no cell defines."""
    defined = {name for cell in cells(page) for name in cell.names()}
    for number, line in lines_outside_code(page.lines):
        for match in _REFERENCE.finditer(line):
            if match[1].split(".")[0] not in defined:
                yield Finding(
                    line=number,
                    code="undefined_inline_ref",
                    message=f"Inline reference `{match[1]}` is not defined in python cells",
                    context=match[0],
                )


def find_with_patterns(page: Page) -> Iterator[Finding]:
    """Report undefined references, and those that cannot or should not be filled in."""
    yield from find(page)
    in_grid = lines_in_grid_tables(page)
    for number, line in enumerate(page.lines, 1):
        text = line.strip()[:160]
        if number in in_grid and "`{python}" in line:
            yield Finding(
                line=number,
                code="grid_table_inline_python",
                message="Inline Python in grid tables is unsupported",
                context=text,
            )
        if _FSTRING.search(line):
            yield Finding(
                line=number,
                code="inline_fstring",
                message="Inline f-string should be precomputed in Python cell",
                context=text,
                severity="warning",
            )
        if _CALL.search(line):
            yield Finding(
                line=number,
                code="inline_function_call",
                message="Inline function call should be precomputed in Python cell",
                context=text,
                severity="warning",
            )
        if _IN_OPTION.match(line):
            yield Finding(
                line=number,
                code="yaml_option_inline_python",
                message="Inline Python in YAML fig/tbl/lst metadata will not render",
                context=text,
            )


def _with_options(options: Mapping[str, Any]) -> Check:
    """Also report references that Quarto cannot fill in, with ``--check-patterns``."""
    return WITH_PATTERNS if options.get("check_patterns") else CHECK


CHECK = Check(
    group="refs",
    name="inline",
    report_name="inline-refs",
    description="Validate inline Python refs and rendering hazard patterns",
    find=find,
    with_options=_with_options,
)
WITH_PATTERNS = replace(CHECK, find=find_with_patterns)
