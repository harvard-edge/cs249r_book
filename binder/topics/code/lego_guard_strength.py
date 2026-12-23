"""A guard protects what the sentence claims, not only that a value exists.

A guard should fail when a changed specification makes the prose wrong. Almost every
quantity in the book is positive, so ``check(hours > 0)`` passes before and after.

Bad:

    check(speedup > 0, "speedup")

Good, for prose that says "roughly tenfold":

    check(9 < speedup < 11, "speedup is roughly tenfold")
"""

from __future__ import annotations

import ast
import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.code.cells import cells

_WEAK = (
    (re.compile(r".+\bis\s+(?:not\s+)?None"), "existence only"),
    (re.compile(r"len\s*\(.+\)\s*(?:>|>=|!=)\s*0"), "non-empty only"),
    (re.compile(r".+?(?:>|>=|!=)\s*0(?:\.0+)?\s*(?:\*\s*[\w.]+)?"), "positivity only"),
)


def find(page: Page) -> Iterator[Finding]:
    """Report ``check()`` calls that only test for existence or a positive value."""
    for cell in cells(page):
        for node in ast.walk(cell.tree()):
            is_guard = isinstance(node, ast.Call) and getattr(node.func, "id", "") == "check"
            if not is_guard or not node.args:
                continue
            source = ast.get_source_segment(cell.source, node.args[0]) or ""
            condition = " ".join(source.split())
            why = next((why for weak, why in _WEAK if weak.fullmatch(condition)), "")
            if why:
                yield Finding(
                    line=cell.line + node.lineno,
                    code="lego_guard_strength",
                    message=f"Guard asserts {why}; bound the prose claim instead",
                    context=condition[:120],
                    severity="warning",
                )


CHECK = Check(
    group="code",
    name="lego-guard-strength",
    report_name="lego-guard-strength",
    description="Stage-3 check() guards must bound the prose claim",
    find=find,
    note="stage-3 check() guards must bound the prose claim, not merely assert existence "
    "or positivity",
    default=False,
)
