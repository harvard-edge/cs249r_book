"""Code that draws a figure says where the figure's numbers came from.

Bad: a plotting cell with no comment, or ``# Provenance: see text``. Good::

    # Provenance: measured throughput from data/throughput.csv, Table 3 of @demo2025paper

The comment must say whether the numbers were measured, modeled, assumed, or constructed, or
name a CSV file. Measured numbers must come from a dataset or from MLSysIM, not from a list
typed into the code.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Iterator, Optional

from binder.cli.core.qmd import PythonCell, iter_python_cells
from binder.topics.check import Check, Finding, Page
from binder.topics.datasets.files import placeholder, reassurance, word_count
from binder.topics.datasets.manifest import sealed

_FIGURE = re.compile(r"(?m)^(:{3,})\s*\{#(fig-[^\s}]+)[^\n]*\n(.*?)^\1[ \t]*$", re.DOTALL)
_PROVENANCE = re.compile(r"\s*#.*?\bProvenance\s*:")
_STATUS = re.compile(
    r"\b(?:measured|modeled|assumed|constructed|analytical|schematic|illustrative|derived"
    r"|simulated)\b|\.csv",
    re.IGNORECASE,
)
_MEASURED = re.compile(r"(?<!\bnot\s)(?<!\bnon-)\bmeasured\b", re.IGNORECASE)
_MLSYSIM = re.compile(r"\b(?:mlsysim|Scenarios|Specs|Literature|Constants)\b")
_LAYOUT = re.compile(
    r"tick|lim|figsize|ratio|width|height|alpha|zorder|dash|pad|margin|box|level", re.IGNORECASE
)


def find(page: Page) -> Iterator[Finding]:
    """Report figures whose code does not account for its numbers."""
    for figure in _FIGURE.finditer(page.text):
        cell = next(iter_python_cells(figure.group(3)), None)
        if cell is None:
            continue
        first_line = page.text.count("\n", 0, figure.start(3)) + cell.body_start_line
        lines = cell.code.splitlines()
        start = next((i for i, line in enumerate(lines) if _PROVENANCE.match(line)), None)
        name = figure.group(2)
        if start is None:
            yield Finding(
                line=first_line,
                code="figure_missing_cell_provenance",
                message=f"The code of #{name} has no 'Provenance:' comment.",
                context=f"#{name}",
            )
        elif problem := _problem(page, name, cell, _comment(lines[start:])):
            code, message = problem
            yield Finding(
                line=first_line + start,
                code=code,
                message=f"#{name} {message}",
                context=lines[start].strip()[:140],
            )


def _comment(lines: list[str]) -> str:
    """Return the comment lines at the start of *lines* as one line."""
    end = next((i for i, line in enumerate(lines) if not line.strip().startswith("#")), len(lines))
    return " ".join(line.strip() for line in lines[:end])


def _problem(
    page: Page, figure: str, cell: PythonCell, provenance: str
) -> Optional[tuple[str, str]]:
    """Return the code and message for the first thing wrong with a comment."""
    if word := reassurance(provenance) or placeholder(provenance):
        return "figure_stub_cell_provenance", f"has {word!r} in its 'Provenance:' comment."
    if word_count(provenance) < 6 or not _STATUS.search(provenance):
        return (
            "figure_stub_cell_provenance",
            "does not say whether its numbers were measured, modeled, assumed, or constructed.",
        )
    if not _MEASURED.search(provenance) or "inputs (constructed)" in provenance.lower():
        return None
    if not (_MLSYSIM.search(page.text) or "load_series(" in cell.code or _sealed(page, figure)):
        return (
            "figure_unbacked_measured_cell",
            "says its numbers were measured, but no dataset or MLSysIM entry holds them.",
        )
    if typed := _typed_numbers(cell.code):
        return (
            "figure_unbacked_measured_cell",
            f"says its numbers were measured, but {typed!r} is typed into the code.",
        )
    return None


def _sealed(page: Page, figure: str) -> bool:
    """Return True if a sealed dataset lists the figure."""
    target = f"{Path(page.path).parts[0]}:{figure}"
    try:
        records = sealed(page.root).values()
    except (OSError, ValueError):
        return False
    return any(target in entry.get("custom", {}).get("figures", ()) for entry in records)


def _typed_numbers(code: str) -> Optional[str]:
    """Return the variable that is given a list of five or more numbers that look like data."""
    try:
        tree = ast.parse(code)
    except SyntaxError:  # reported by code --scope python-syntax
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        name = ast.unparse(node.targets[0])
        lists = (n for n in ast.walk(node.value) if isinstance(n, (ast.List, ast.Tuple)))
        if not _LAYOUT.search(name) and any(_looks_like_data(values.elts) for values in lists):
            return name
    return None


def _looks_like_data(items: list[ast.expr]) -> bool:
    """Return False for round numbers and powers of ten, which are usually axis values."""
    values = [item.value for item in items if isinstance(item, ast.Constant)]
    if (
        len(items) < 5
        or len(values) < len(items)
        or any(type(v) not in (int, float) for v in values)
    ):
        return False
    powers = all(v > 0 and math.isclose(math.log10(v) % 1, 0, abs_tol=1e-9) for v in values)
    return not powers and any(isinstance(v, float) and v * 2 != int(v * 2) for v in values)


CHECK = Check(
    group="figures",
    name="cell-provenance",
    report_name="figure-cell-provenance",
    description="Code that draws a figure says where its numbers came from",
    find=find,
    note="figure code has a Provenance: comment",
    guide="books/DATA_PROVENANCE.md",
)
