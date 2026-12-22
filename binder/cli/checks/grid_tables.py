"""
Detect grid tables in Quarto/Markdown files.

Grid tables use + for corners and borders. Pipe tables are the book's canonical standard.
"""
from __future__ import annotations

import re


def find_grid_tables(content: str) -> list[tuple[int, int, list[str]]]:
    """Find all grid tables in content."""
    lines = content.split('\n')
    tables = []
    i = 0
    in_fence = False
    fence = ""

    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        # Fenced code blocks hold ASCII-art diagrams that look like grid tables.
        # Flagging one would be a false positive on an intentional drawing.
        if not in_fence and stripped.startswith("```"):
            in_fence = True
            fence = stripped[: len(stripped) - len(stripped.lstrip("`"))]
            i += 1
            continue
        if in_fence:
            if stripped.startswith(fence) and not stripped[len(fence):].strip():
                in_fence = False
            i += 1
            continue
        if re.match(r'^\+[-:=+]+\+\s*$', line):
            start = i
            table_lines = [line]
            i += 1
            while i < len(lines):
                current = lines[i]
                if re.match(r'^\+[-:=+]+\+\s*$', current) or current.strip().startswith('|'):
                    table_lines.append(current)
                    i += 1
                else:
                    break
            if any('=' in line for line in table_lines):
                tables.append((start, i - 1, table_lines))
        else:
            i += 1

    return tables


def check_grid_tables(content: str) -> list[tuple[int, str]]:
    """Check for grid tables in content."""
    tables = find_grid_tables(content)
    issues = []
    for start, end, table_lines in tables:
        data_line = next((l for l in table_lines if l.startswith('|')), '')
        preview = data_line[:60] + '...' if len(data_line) > 60 else data_line
        issues.append((start + 1, f"Grid table ({end - start + 1} lines): {preview}"))
    return issues
