"""Checks of the Python in pages: python-syntax, inline-python, and inline (``refs`` group).

The other checks of this group are in ``binder/topics/refs``.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, List, Set, Tuple

from binder.cli.core.validation_types import (
    ASSIGN_PATTERN,
    CELL_END_PATTERN,
    CELL_START_PATTERN,
    CLASS_DEF_PATTERN,
    GRID_TABLE_SEP_PATTERN,
    INLINE_REF_PATTERN,
    TUPLE_ASSIGN_PATTERN,
    ValidationIssue,
    ValidationRunResult,
    _inline_python_latex_operator_warnings,
    _inline_python_math_spans,
)


def run_python_syntax(vc: Any, root: Path) -> ValidationRunResult:
    """Compile every ```{python} code block to catch syntax errors."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    block_start_re = re.compile(r"^```\{python\}")
    block_end_re = re.compile(r"^```\s*$")

    for file in files:
        content = vc._read_text(file)
        lines = content.split("\n")
        rel = vc._relative_file(file)

        in_block = False
        block_lines: List[str] = []
        block_start_line = 0

        for i, line in enumerate(lines, start=1):
            if block_start_re.match(line):
                in_block = True
                block_lines = []
                block_start_line = i
                continue
            if in_block and block_end_re.match(line):
                in_block = False
                # 2026-09-20: Keep #| directives as Python comments so
                # SyntaxError line numbers match the QMD source. This gate
                # caught six malformed Volume IV cells during reader review.
                source = "\n".join(block_lines)
                if not source.strip():
                    continue
                try:
                    compile(source, f"{rel}:{block_start_line}", "exec")
                except SyntaxError as exc:
                    err_line = block_start_line + (exc.lineno or 1)
                    issues.append(ValidationIssue(
                        file=rel,
                        line=err_line,
                        code="python_syntax",
                        message=f"Python syntax error: {exc.msg}",
                        severity="error",
                        context=(exc.text or "").strip()[:120],
                        suggestion="Fix the cell so it compiles; ./binder/binder check code --scope exec "
                                   "--path <file> also runs it.",
                    ))
                continue
            if in_block:
                block_lines.append(line)

    return ValidationRunResult(
        name="python-syntax",
        description="Validate Python code block syntax (compile check)",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_inline_python(vc: Any, root: Path) -> ValidationRunResult:
    """refs --scope inline-python: flag inline Python syntax and placement hazards.

    Outside code fences, reports missing or dollar-sign backticks, inline Python in display or
    inline math, in grid tables, or unwrapped by backticks, plus warnings for non-canonical
    values next to LaTeX operators and inline Python in headings.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    regex_checks = [
        ("missing_backtick", re.compile(r"(?<!`)(\{python\}\s+\w+`)"), "Missing opening backtick before {python}", "error"),
        ("dollar_as_backtick", re.compile(r"\$\{python\}\s+\w+`"), "Dollar sign used instead of backtick before {python}", "error"),
        ("display_math", re.compile(r"\$\$[^$]*`?\{python\}"), "Inline Python inside $$...$$ display math", "error"),
    ]

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code_block = False
        in_grid = False

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                continue
            if in_code_block:
                continue

            for code, pattern, message, severity in regex_checks:
                for match in pattern.finditer(line):
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code=code,
                        message=message,
                        severity=severity,
                        context=match.group(0)[:160],
                    ))

            for ref in _inline_python_latex_operator_warnings(line):
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="latex_adjacent_raw",
                    message="Non-canonical inline Python adjacent to LaTeX operator",
                    severity="warning",
                    context=ref[:160],
                ))

            for math_span in _inline_python_math_spans(line):
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="python_in_math",
                    message="Inline Python inside $...$ math can render incorrectly",
                    severity="error",
                    context=math_span[:160],
                ))

            if GRID_TABLE_SEP_PATTERN.match(stripped):
                in_grid = True
            elif in_grid and not stripped.startswith("|") and stripped:
                in_grid = False

            if in_grid and "`{python}" in line:
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="grid_table_python",
                    message="Inline Python in grid table; convert to pipe table",
                    severity="error",
                    context=line.strip()[:160],
                ))

            # Unwrapped {python} — missing backticks entirely
            # Match {python} NOT preceded by ` and NOT at start of #| label line
            if "{python}" in line and not stripped.startswith("#|"):
                for um in re.finditer(r"(?<!`)\{python\}\s+\w+", line):
                    # Make sure it's not inside a backtick span
                    before = line[:um.start()]
                    if before.count("`") % 2 == 0:  # even backticks = not inside span
                        issues.append(ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="unwrapped_python",
                            message="Inline Python missing backtick wrapping — will render as literal text",
                            severity="error",
                            context=um.group(0)[:120],
                        ))

            # Inline Python in headings — fragile for TOC/bookmarks/PDF
            if stripped.startswith("#") and not stripped.startswith("#|") and "`{python}" in line:
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="python_in_heading",
                    message="Inline Python in heading — fragile for TOC, bookmarks, and PDF",
                    severity="warning",
                    context=stripped[:120],
                ))

    return ValidationRunResult(
        name="inline-python",
        description="Validate inline Python syntax and placement",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_inline_refs(
    vc: Any, root: Path, check_patterns: bool, check_scope: bool = False
) -> ValidationRunResult:
    """refs --scope inline: flag inline Python references not defined in Python cells.

    A reference resolves when its name, or the name before a dot, is assigned or defined as a
    class in a Python cell of the same file. ``check_patterns`` adds grid-table, inline
    f-string, inline call, and YAML caption hazards. ``check_scope`` is retired and only
    reports that it is.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    yaml_option_inline = re.compile(r"^#\|\s*(fig-cap|tbl-cap|lst-cap|fig-alt):\s*.*`\{python\}")
    inline_fstring = re.compile(r"`\{python\}\s*f\"[^`]+`")
    inline_func_call = re.compile(r"`\{python\}\s*\w+\([^`]+\)`")

    for file in files:
        lines = vc._read_text(file).splitlines()
        refs: List[Tuple[int, str]] = []
        compute_vars: Set[str] = set()
        compute_classes: Set[str] = set()
        in_cell = False

        for idx, line in enumerate(lines, 1):
            if CELL_START_PATTERN.match(line.strip()):
                in_cell = True
                continue
            if in_cell and CELL_END_PATTERN.match(line.strip()):
                in_cell = False
                continue
            if in_cell:
                cls_match = CLASS_DEF_PATTERN.match(line.strip())
                if cls_match:
                    compute_classes.add(cls_match.group(1))
                assign = ASSIGN_PATTERN.match(line.strip())
                if assign:
                    compute_vars.add(assign.group(1))
                tuple_assign = TUPLE_ASSIGN_PATTERN.match(line.strip())
                if tuple_assign:
                    for name in re.split(r'\s*,\s*', tuple_assign.group(1)):
                        compute_vars.add(name.strip())

            for match in INLINE_REF_PATTERN.finditer(line):
                refs.append((idx, match.group(1)))

        for line_no, ref in refs:
            if "." in ref:
                cls_name = ref.split(".", 1)[0]
                resolved = cls_name in compute_classes or cls_name in compute_vars
            else:
                resolved = ref in compute_vars
            if not resolved:
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=line_no,
                    code="undefined_inline_ref",
                    message=f"Inline reference `{ref}` is not defined in python cells",
                    severity="error",
                    context=f"`{{python}} {ref}`",
                ))

        if check_patterns:
            in_grid = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if GRID_TABLE_SEP_PATTERN.match(stripped):
                    in_grid = True
                elif in_grid and stripped and not stripped.startswith("|"):
                    in_grid = False
                if in_grid and "`{python}" in line:
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="grid_table_inline_python",
                        message="Inline Python in grid tables is unsupported",
                        severity="error",
                        context=stripped[:160],
                    ))
                if inline_fstring.search(line):
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="inline_fstring",
                        message="Inline f-string should be precomputed in Python cell",
                        severity="warning",
                        context=stripped[:160],
                    ))
                if inline_func_call.search(line):
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="inline_function_call",
                        message="Inline function call should be precomputed in Python cell",
                        severity="warning",
                        context=stripped[:160],
                    ))
                if yaml_option_inline.search(line):
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="yaml_option_inline_python",
                        message="Inline Python in YAML fig/tbl/lst metadata will not render",
                        severity="error",
                        context=stripped[:160],
                    ))
    if check_scope:
        # The class-body scope analysis lived in
        # binder/tools/scripts/maintenance/validate_inline_refs.py, retired
        # in b643113bce. Say so instead of crashing on the import.
        issues.append(ValidationIssue(
            file="(binder)",
            line=0,
            code="check_scope_retired",
            message="--check-scope is retired: its class-body scope analysis was removed "
                    "with validate_inline_refs.py, so nothing was scope-checked.",
            severity="error",
            suggestion="Drop --check-scope; undefined inline refs are still caught "
                       "by ./binder/binder check refs --scope inline.",
        ))

    return ValidationRunResult(
        name="inline-refs",
        description="Validate inline Python refs and rendering hazard patterns",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )
