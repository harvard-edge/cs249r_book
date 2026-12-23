"""Align the columns of pipe tables.

Before::

    | **Layer** | **Parameters** |
    |:--|--:|
    | Linear | 1,024 |

After::

    | **Layer** | **Parameters** |
    |:----------|---------------:|
    | Linear    |          1,024 |

This module turns text into text. ``binder format prettify`` writes the file.
"""

from __future__ import annotations

import re

_SEPARATOR_CELL = re.compile(r"^:?-+:?$")
_CODE_FENCE = re.compile(r"^(`{3,}|~{3,})")


def align_tables(text: str) -> tuple[str, int]:
    """Return ``text`` with every pipe table aligned, and how many tables changed."""
    lines = text.split("\n")
    changed = 0
    for start, table in find_tables(lines):
        aligned = align_table(table)
        if [line.rstrip() for line in table] != [line.rstrip() for line in aligned]:
            lines[start:start + len(table)] = aligned
            changed += 1
    return "\n".join(lines), changed


def find_tables(lines: list[str]) -> list[tuple[int, list[str]]]:
    """Return ``(start index, table lines)`` for each pipe table outside code blocks."""
    tables = []
    in_code = False
    index = 0
    while index < len(lines):
        text = lines[index].strip()
        if _CODE_FENCE.match(text):
            in_code = not in_code
        elif not in_code and text.startswith("|") and "|" in text[1:]:
            start = index
            index += 1
            while index < len(lines) and re.match(r"^\s*\|(.*\|)?\s*$", lines[index]):
                index += 1
            table = lines[start:index]
            if any(is_separator(line) for line in table) and len(table) > 1:
                tables.append((start, table))
            continue
        index += 1
    return tables


def is_separator(line: str) -> bool:
    """True for a row such as ``|:---|---:|``."""
    text = line.strip()
    if not text.startswith("|") or not text.endswith("|"):
        return False
    cells = (cell.strip() for cell in text[1:-1].split("|"))
    return all(_SEPARATOR_CELL.match(cell) for cell in cells if cell)


def align_table(table: list[str]) -> list[str]:
    """Pad every cell so the columns line up. The number of lines never changes."""
    separator = next((i for i, line in enumerate(table) if is_separator(line)), None)
    if separator is None:
        return table
    markers = [cell.strip() for cell in table[separator].strip().strip("|").split("|")]
    rows = [_cells(line) for i, line in enumerate(table) if i != separator]
    columns = max(len(markers), *(len(row) for row in rows)) if rows else 0
    if not columns:
        return table
    markers += [""] * (columns - len(markers))
    rows = [row + [""] * (columns - len(row)) for row in rows]
    widths = [max(3, *(len(row[c]) for row in rows)) for c in range(columns)]

    aligned = [
        "|" + "|".join(f" {_pad(*cell)} " for cell in zip(row, markers, widths)) + "|"
        for row in rows
    ]
    rule = "|" + "|".join(_rule(m, w + 2) for m, w in zip(markers, widths)) + "|"
    aligned.insert(separator, rule)
    return aligned


def _cells(line: str) -> list[str]:
    """Split a row into trimmed cells."""
    return [cell.strip() for cell in line.strip()[1:].removesuffix("|").split("|")]


def _pad(cell: str, marker: str, width: int) -> str:
    """Pad a cell to ``width`` on the side its column's marker calls for."""
    if marker.endswith(":"):
        return cell.center(width) if marker.startswith(":") else cell.rjust(width)
    return cell.ljust(width)


def _rule(marker: str, width: int) -> str:
    """Return a separator cell ``width`` wide that keeps the marker's colons."""
    left = ":" if marker.startswith(":") else ""
    right = ":" if marker.endswith(":") else ""
    return left + "-" * (width - len(left) - len(right)) + right
