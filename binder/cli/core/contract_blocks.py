"""Read and write the contract blocks of a chapter.

A contract block is an HTML comment that states the outline the prose is written to. A
chapter has one under its subtitle, and each body section has one under its heading:

    ## The Training-Time Law {#sec-model-training-iron-law-a53f}

    <!-- # SECTION CONTRACT
    Job:
      Turn the work of a run into time, energy, and cost.
    Teaches:
      - Training-time law
    Reader can:
      Estimate how long a run takes and what a gain in utilization saves.
    -->

The ``#`` after ``<!--`` makes the Quarto visual editor highlight the comment. A field is a
name at the start of a line; its value is the indented lines below it, or the rest of its
own line. ``docs/CONTRACT_BLOCKS.md`` explains what each field is for.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from typing import Iterator, Mapping, Sequence

CHAPTER, SECTION = "CHAPTER", "SECTION"
FIELDS: Mapping[str, tuple[str, ...]] = {
    CHAPTER: ("Answer", "Assumes", "Argument", "Leaves out"),
    SECTION: ("Job", "Teaches", "Reader can"),
}
LISTS = ("Leaves out", "Teaches")
FIXED_SECTIONS = (
    "Purpose",
    "Fallacies and Pitfalls",
    "Summary",
    "Historical Perspective and Further Reading",
)
WIDTH = 96

_OPEN = re.compile(r"^<!-- # (CHAPTER|SECTION) CONTRACT[ \t]*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_FIELD = re.compile(r"^([A-Z][A-Za-z ]*):\s*(.*)$")
_SUBTITLE = re.compile(r"^:{3,}\s*\{\.chapter-subtitle\}")
_DIV_CLOSE = re.compile(r"^:{3,}\s*$")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*(\{[^{}]*\})?\s*$")
_ID = re.compile(r"#(sec-[^\s}]+)")


@dataclass(frozen=True)
class Block:
    """One contract block. ``line`` is the 1-based line of its ``<!--``; ``end`` of its ``-->``."""

    kind: str
    line: int
    end: int
    fields: dict[str, list[str]] = field(default_factory=dict)  # name -> paragraphs or items
    problems: tuple[tuple[int, str], ...] = ()

    def text(self, name: str) -> str:
        """Return a prose field as one string."""
        return " ".join(self.fields.get(name, []))

    def items(self, name: str) -> list[str]:
        """Return a list field's entries. ``Teaches: none`` is an empty list."""
        found = self.fields.get(name, [])
        return [] if [entry.casefold() for entry in found] == ["none"] else found


@dataclass(frozen=True)
class Section:
    """A ``##`` heading of a chapter, with the contract block under it, if it has one."""

    line: int
    title: str
    identifier: str
    block: Block | None

    @property
    def is_fixed(self) -> bool:
        """True for the sections every chapter has, whose job the chapter template sets."""
        return self.title in FIXED_SECTIONS


@dataclass(frozen=True)
class Outline:
    """The contract blocks of one chapter, in the order they appear."""

    title: str
    title_line: int
    subtitle: str
    subtitle_end: int  # the line that closes the subtitle div, or 0 if there is none
    chapter: Block | None
    sections: tuple[Section, ...]
    blocks: tuple[Block, ...]  # every block on the page, including misplaced ones


def in_fences(lines: Sequence[str]) -> set[int]:
    """Return the 0-based numbers of the lines of fenced code, the fences included."""
    inside: set[int] = set()
    fence = ""
    for number, line in enumerate(lines):
        mark = _FENCE.match(line)
        if fence:
            inside.add(number)
            closes = mark and mark[1][0] == fence[0] and len(mark[1]) >= len(fence)
            if closes and line.strip() == mark[1]:
                fence = ""
        elif mark:
            fence = mark[1]
            inside.add(number)
    return inside


def read_blocks(lines: Sequence[str]) -> Iterator[Block]:
    """Yield each contract block, noting lines that are not part of a field.

    A block shown inside fenced code is an example, not a block.
    """
    code = in_fences(lines)
    number = 0
    while number < len(lines):
        opened = _OPEN.match(lines[number]) if number not in code else None
        number += 1
        if not opened:
            continue
        start, fields, problems, name = number, {}, [], ""
        while number < len(lines) and lines[number].strip() != "-->":
            line = lines[number]
            number += 1
            named = _FIELD.match(line)
            if named:
                name = named[1]
                if name in fields:
                    problems.append((number, f"{name} appears twice"))
                fields[name] = [named[2]] if named[2] else []
            elif not line.strip():
                continue
            elif not name or not line.startswith("  "):
                problems.append((number, f"not part of a field: {line.strip()[:40]!r}"))
            elif name in LISTS and line.strip().startswith("- "):
                fields[name].append(line.strip()[2:].strip())
            elif fields[name]:
                fields[name][-1] += " " + line.strip()
            else:
                fields[name].append(line.strip())
        if number >= len(lines):
            problems.append((start, "the block is never closed with a line that is only -->"))
            number = len(lines) - 1
        number += 1
        yield Block(opened[1], start, number, fields, tuple(problems))


def read_outline(text: str) -> Outline:
    """Find a chapter's title, subtitle, body sections, and the block that belongs to each."""
    lines = text.split("\n")
    blocks = tuple(read_blocks(lines))
    by_line = {block.line: block for block in blocks}
    title, title_line, subtitle, subtitle_end = "", 0, "", 0
    sections: list[Section] = []
    code = in_fences(lines)
    inside = {n for block in blocks for n in range(block.line, block.end + 1)}
    for number, line in enumerate(lines, 1):
        if number - 1 in code or number in inside:
            continue
        if _SUBTITLE.match(line) and not subtitle_end:
            rest = range(number, len(lines))
            close = next((n for n in rest if _DIV_CLOSE.match(lines[n])), None)
            if close is not None:
                subtitle, subtitle_end = " ".join(lines[number:close]).strip(), close + 1
        heading = _HEADING.match(line)
        if not heading:
            continue
        if len(heading[1]) == 1 and not title_line:
            title, title_line = heading[2], number
        elif len(heading[1]) == 2:
            identifier = _ID.search(heading[3] or "")
            sections.append(
                Section(
                    number,
                    heading[2],
                    identifier[1] if identifier else "",
                    by_line.get(_next_content(lines, number)),
                )
            )
    chapter = by_line.get(_next_content(lines, subtitle_end)) if subtitle_end else None
    if chapter and chapter.kind != CHAPTER:
        chapter = None
    return Outline(title, title_line, subtitle, subtitle_end, chapter, tuple(sections), blocks)


def _next_content(lines: Sequence[str], after: int) -> int:
    """Return the 1-based number of the first line with text after line ``after``."""
    for number in range(after, len(lines)):
        if lines[number].strip():
            return number + 1
    return 0


def write_block(kind: str, values: Mapping[str, str | Sequence[str]]) -> str:
    """Return the text of a block, with its fields in the standard order and wrapped."""
    out = [f"<!-- # {kind} CONTRACT"]
    for name in FIELDS[kind]:
        value = values[name]
        out.append(f"{name}:")
        whole = {"break_long_words": False, "break_on_hyphens": False}  # a name stays in one piece
        if isinstance(value, str):
            out += textwrap.wrap(value, WIDTH, initial_indent="  ", subsequent_indent="  ", **whole)
        elif not value:
            out[-1] += " none"
        else:
            for item in value:
                out += textwrap.wrap(
                    item, WIDTH, initial_indent="  - ", subsequent_indent="    ", **whole
                )
    return "\n".join([*out, "-->"])


def render_outline(path: str, outline: Outline) -> str:
    """Return a chapter's contract as a Markdown page: the argument, then each section's job."""
    page = [f"## {outline.title}", "", f"`{path}`", ""]
    if outline.subtitle:
        page += [f"**Question.** {outline.subtitle}", ""]
    if outline.chapter:
        for name in ("Answer", "Assumes", "Argument"):
            page += [f"**{name}.** {outline.chapter.text(name)}", ""]
        page += ["**Leaves out.** " + "; ".join(outline.chapter.items("Leaves out")), ""]
    number = 0
    for section in outline.sections:
        if section.is_fixed:
            continue
        number += 1
        page.append(f"{number}. **{section.title}**")
        if section.block:
            teaches = "; ".join(section.block.items("Teaches")) or "none"
            page += [
                f"   - Job: {section.block.text('Job')}",
                f"   - Teaches: {teaches}",
                f"   - Reader can: {section.block.text('Reader can')}",
            ]
        else:
            page.append("   - (no contract block)")
    return "\n".join(page) + "\n"
