#!/usr/bin/env python3
"""LEGO exported-variable liveness check.

This powers::

    ./binder/binder check code --scope lego-dead-code

Binder owns the implementation; pre-commit reaches it through ``binder check``.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    from cli.checks.generated_paths import is_generated
except ImportError:  # pragma: no cover - package-relative import path
    from binder.cli.checks.generated_paths import is_generated

CELL_START = re.compile(r"^```\{python\}")
CELL_END = re.compile(r"^```\s*$")
CLASS_DEF = re.compile(r"^class\s+([A-Za-z_]\w*)", re.MULTILINE)
# Most chapter cells identify the four stages without a literal LEGO banner.
LOAD_HEADER = re.compile(r"^\s*#.*\b1\.\s*LOAD\b", re.MULTILINE)
OUTPUT_HEADER = re.compile(r"#.*\b4\.\s*OUTPUT\b")
SECTION_HEADER = re.compile(r"^\s*#.*\b\d+\.\s+[A-Z]")
ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*=")
QUIZ_META = re.compile(r"^quiz:\s*[\"']?([^\s\"']+)", re.MULTILINE)
QUIZ_REF = re.compile(r"`\{python\}\s*([^`]*?)\s*`")


@dataclass(frozen=True)
class Violation:
    """One LEGO structure or unused-export finding in a QMD file."""

    file: str
    line: int
    code: str
    message: str
    context: str = ""


def _paren_delta(line: str) -> int:
    """Approximate bracket depth for skipping wrapped call arguments."""
    return line.count("(") + line.count("[") - line.count(")") - line.count("]")


def _python_cells(lines: list[str]) -> Iterable[tuple[int, list[tuple[int, str]]]]:
    """Yield Python cell line spans as ``(start_line, [(lineno, text), ...])``."""
    in_cell = False
    start_line = 0
    cell: list[tuple[int, str]] = []

    for lineno, line in enumerate(lines, 1):
        if not in_cell and CELL_START.match(line):
            in_cell = True
            start_line = lineno
            cell = []
            continue
        if in_cell and CELL_END.match(line):
            yield start_line, cell
            in_cell = False
            start_line = 0
            cell = []
            continue
        if in_cell:
            cell.append((lineno, line))


def _quiz_references(path: Path, text: str) -> tuple[Path | None, list[str]]:
    """Return the chapter's quiz file and the chapter values its text refers to."""
    meta = QUIZ_META.search(text)
    quiz = path.parent / meta.group(1) if meta else None
    if quiz is None or not quiz.is_file():
        return None, []
    return quiz, QUIZ_REF.findall(quiz.read_text(encoding="utf-8"))


def _quiz_violations(quiz: Path, refs: list[str], text: str) -> list[Violation]:
    """Report quiz references that the chapter's cells cannot fill in."""
    out: list[Violation] = []

    def report(message: str) -> None:
        out.append(Violation(file=str(quiz), line=0, code="lego_quiz_reference", message=message))

    if refs and "emit_quiz(" not in text:
        report("Quiz refers to chapter values, but the chapter has no `emit_quiz` cell.")
    exports: dict[str, set[str]] = {}
    for _start, cell in _python_cells(text.splitlines()):
        name = None
        for _lineno, line in cell:
            class_match = CLASS_DEF.match(line)
            assign_match = ASSIGN.match(line)
            if class_match:
                name = class_match.group(1)
                exports.setdefault(name, set())
            elif name and assign_match:
                exports[name].add(assign_match.group(1))
    for ref in sorted(set(refs)):
        class_name, _, var = ref.partition(".")
        if var not in exports.get(class_name, set()):
            report(f"Quiz reference `{ref}` is not defined in the chapter.")
    return out


def audit_file(path: Path) -> list[Violation]:
    """Return dead-code / structure violations for one QMD file and its quiz."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    quiz, quiz_refs = _quiz_references(path, text)
    out: list[Violation] = _quiz_violations(quiz, quiz_refs, text) if quiz else []
    used_in_quiz = set(quiz_refs)

    for start_line, cell in _python_cells(lines):
        cell_text = "\n".join(line for _, line in cell)
        if "LEGO" not in cell_text and not LOAD_HEADER.search(cell_text):
            continue

        class_match = CLASS_DEF.search(cell_text)
        if not class_match:
            continue
        class_name = class_match.group(1)

        output_idx = None
        for idx, (_lineno, line) in enumerate(cell):
            if OUTPUT_HEADER.search(line):
                output_idx = idx
                break

        if output_idx is None:
            out.append(
                Violation(
                    file=str(path),
                    line=start_line,
                    code="lego_output_missing",
                    message=(
                        f"LEGO block class `{class_name}` is missing a "
                        "`# ... 4. OUTPUT` section. Every exported prose "
                        "value should live in that section."
                    ),
                )
            )
            continue

        output_lines: list[tuple[int, str]] = []
        for idx in range(output_idx + 1, len(cell)):
            lineno, line = cell[idx]
            if SECTION_HEADER.search(line):
                break
            output_lines.append((lineno, line))

        output_text = "\n".join(line for _, line in output_lines)
        paren_depth = 0
        for lineno, line in output_lines:
            in_wrapped_expr = paren_depth > 0
            paren_depth = max(0, paren_depth + _paren_delta(line))
            if in_wrapped_expr:
                continue

            assign_match = ASSIGN.match(line)
            if not assign_match:
                continue

            var = assign_match.group(1)
            if var.startswith("_") or var == "RS":
                continue

            full_ref = f"{class_name}.{var}"
            if full_ref in text or full_ref in used_in_quiz:
                continue

            alias_pattern = re.compile(r"\b[A-Za-z0-9_]+\." + re.escape(var) + r"\b")
            if alias_pattern.search(text):
                continue

            # If the output variable is only assigned once and never used to
            # construct another exported value, it is dead prose-facing output.
            if output_text.count(var) > 1:
                continue

            out.append(
                Violation(
                    file=str(path),
                    line=lineno,
                    code="lego_dead_code",
                    message=f"Exported LEGO variable `{full_ref}` is never used in prose.",
                    context=line.strip()[:160],
                )
            )

    return out


def qmd_files(paths: Iterable[Path]) -> list[Path]:
    """Expand files/directories into QMD files."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            # 2026-10-12: render output (_build, .quarto, *_files) holds stale
            # copies of chapters; scanning it reported variables already removed.
            files.extend(sorted(p for p in path.rglob("*.qmd") if not is_generated(p, path)))
        elif path.suffix == ".qmd" and path.exists():
            files.append(path)
    return sorted(dict.fromkeys(files))


def audit_paths(paths: Iterable[Path]) -> list[Violation]:
    """Audit every QMD file under *paths*, skipping files that cannot be read or decoded."""
    violations: list[Violation] = []
    for path in qmd_files(paths):
        try:
            violations.extend(audit_file(path))
        except (OSError, UnicodeDecodeError):
            continue
    return violations


def _default_paths() -> list[Path]:
    """Return ``[books]`` if it exists relative to the working directory, else ``[.]``."""
    base = Path("books")
    if base.exists():
        return [base]
    return [Path(".")]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: audit files or directories and print violations grouped by file.

    Returns 1 if any violation was found, otherwise 0.
    """
    parser = argparse.ArgumentParser(description="Check for unused LEGO variables.")
    parser.add_argument("files", nargs="*", help="Files or directories to check")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.files] if args.files else _default_paths()
    violations = audit_paths(paths)

    if violations:
        by_file: dict[str, list[Violation]] = {}
        for violation in violations:
            by_file.setdefault(violation.file, []).append(violation)
        for file, file_violations in by_file.items():
            print(f"\n{file}")
            for violation in file_violations:
                loc = f":{violation.line}" if violation.line else ""
                print(f"  - {violation.code}{loc}: {violation.message}")
        print(
            "\nFix these by deleting unused exports from the 4. OUTPUT section "
            "or using them in prose."
        )
        return 1

    print("LEGO variable checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
