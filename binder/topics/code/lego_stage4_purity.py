"""The OUTPUT stage only formats values that earlier stages computed.

Bad:

    # ┌── 4. OUTPUT ──
    hours = seconds / 3600
    hours_str = MarkdownStr(fmt(hours))

Good, with ``hours`` computed in stage 2:

    # ┌── 4. OUTPUT ──
    hours_str = fmt(hours)
"""

from __future__ import annotations

import ast
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import cells, stage

_DISPLAY_NAMES = ("_str", "_math", "_eq", "_frac")


def _called(node: ast.AST) -> str:
    """Return the name of the function that a call runs, or an empty string."""
    if not isinstance(node, ast.Call):
        return ""
    return getattr(node.func, "id", getattr(node.func, "attr", ""))


def _wrapped_formatter(value: ast.expr) -> str:
    """Return the formatter that ``MarkdownStr(...)`` needlessly wraps, or an empty string."""
    if _called(value) != "MarkdownStr":
        return ""
    names = (_called(node) for node in ast.walk(value))
    return next((name for name in names if name.startswith("fmt") or name == "sci_latex"), "")


def _problem(name: str, value: ast.expr) -> Optional[tuple[str, str]]:
    """Return the (code, message) for an assignment that does not belong in OUTPUT."""
    if not name.endswith(_DISPLAY_NAMES):
        return "lego_stage4_intermediate_var", (
            f"Intermediate variable '{name}' defined in stage 4 (OUTPUT), which holds only "
            f"strings for the prose, ending in {', '.join(_DISPLAY_NAMES)}. "
            "Move calculations to stage 2 (EXECUTE)."
        )
    if isinstance(value, (ast.BinOp, ast.UnaryOp)):
        return "lego_stage4_raw_arithmetic", (
            f"Raw arithmetic assigned to '{name}' in stage 4. Compute the number in stage 2 "
            "(EXECUTE) and format it here with an mlsysim.fmt helper."
        )
    if formatter := _wrapped_formatter(value):
        return "lego_stage4_double_wrapping", (
            f"Redundant wrapper '{name} = MarkdownStr(...{formatter}(...)...)'. "
            f"{formatter} already returns a MarkdownStr."
        )
    return None


def find(page: Page) -> Iterator[Finding]:
    """Report arithmetic, helper variables, and double formatting in the OUTPUT stage."""
    for cell in cells(page):
        output = next((n for n, line in cell.numbered() if stage(line) == 4), None)
        if output is None:
            continue
        for item in (item for node in cell.classes() for item in node.body):
            if not isinstance(item, ast.Assign) or cell.line + item.lineno < output:
                continue
            for target in item.targets:
                if not isinstance(target, ast.Name) or target.id.startswith("_"):
                    continue
                if problem := _problem(target.id, item.value):
                    yield Finding(cell.line + item.lineno, *problem)


CHECK = Check(
    group="code",
    name="lego-stage4-purity",
    report_name="lego-stage4-purity",
    description="LEGO Stage 4 purity scan",
    find=find,
    note="stage 4 (OUTPUT) only formats values that earlier stages computed",
    default=False,
)
