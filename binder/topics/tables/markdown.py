"""Markdown table parsing shared by the checks in this topic."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Optional

PIPE_ROW = re.compile(r"^\s*\|.+\|\s*$")
PIPE_ROW_START = re.compile(r"^\s*\|.+\|")  # also matches text after the last pipe
PIPE_SEPARATOR = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
LABELED_CAPTION = re.compile(r"^\s*:\s+.+\{#tbl-[\w-]+", re.M)

_GRID_BORDER = re.compile(r"^\+[-:=+]+\+\s*$")
_DIV_FENCE = re.compile(r"^:::+\s*\{|^:::\s*$")


def starts_pipe_table(lines: list[str], index: int) -> bool:
    """True when ``lines[index]`` is a header row followed by a separator row."""
    return (
        PIPE_ROW.match(lines[index]) is not None
        and index + 1 < len(lines)
        and PIPE_SEPARATOR.match(lines[index + 1]) is not None
    )


def follows_table(lines: list[str], caption: int) -> bool:
    """True when the nearest content above the caption is a table row."""
    for line in reversed(lines[:caption]):
        text = line.strip()
        if text and not text.startswith(("\\index{", ":::")):
            return PIPE_ROW_START.match(line) is not None
    return False


def is_prose(lines: list[str]) -> list[bool]:
    """For each line, True when it is outside code blocks and is not a ``:::`` fence."""
    flags = []
    in_code = False
    for line in lines:
        text = line.rstrip()
        if text.startswith("```"):
            in_code = not in_code
            flags.append(False)
        else:
            flags.append(not in_code and _DIV_FENCE.match(text) is None)
    return flags


@dataclass
class GridTable:
    """A ``+---+`` table. ``start`` and ``caption`` are 0-based line indexes."""

    start: int
    lines: list[str]
    caption: Optional[int] = None
    labeled: bool = False


def find_grid_tables(lines: list[str]) -> Iterator[GridTable]:
    """Yield each grid table outside code blocks, where ASCII drawings look the same."""
    fence = ""
    index = 0
    while index < len(lines):
        text = lines[index].lstrip()
        if fence:
            if text.startswith(fence) and not text[len(fence):].strip():
                fence = ""
        elif text.startswith("```"):
            fence = text[: len(text) - len(text.lstrip("`"))]
        elif _GRID_BORDER.match(lines[index]):
            end = _grid_table_end(lines, index)
            yield _with_caption(lines, index, end)
            index = end
        index += 1


def _grid_table_end(lines: list[str], start: int) -> int:
    """Return the index of the last line of the grid table that begins at ``start``."""
    end = start
    for index in range(start + 1, len(lines)):
        if _GRID_BORDER.match(lines[index]):
            end = index
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if not (following.startswith("|") or _GRID_BORDER.match(following)):
                break
        elif lines[index].startswith("|"):
            end = index
        else:
            break
    return end


def _with_caption(lines: list[str], start: int, end: int) -> GridTable:
    """Build the table and attach a caption when one is the next non-blank line."""
    table = GridTable(start, lines[start:end + 1])
    after = next((i for i in range(end + 1, len(lines)) if lines[i].strip()), None)
    if after is not None and lines[after].strip().startswith(":"):
        table.caption = after
        table.labeled = re.search(r"\{#tbl-[\w-]+\}", lines[after]) is not None
    return table
