"""Read and write the contract blocks of a chapter. Nothing else parses them.

A contract block is an HTML comment that states the outline the prose is written to. A
chapter has one under its subtitle, and each body section has one under its heading:

    ## The Training-Time Law {#sec-model-training-iron-law-a53f}

    <!-- # SECTION CONTRACT
    Question: >-
      What determines the time, energy, and rental cost of a planned run?
    Answer: >-
      The work and the machine's sustained rate set the time, and the time sets the cost.
    Supplies: [1]
    Builds: >-
      Updates happen in order, so their times add up. The total sets the pace to sustain.
    Teaches:
      - Training-time law
    Reader can: >-
      Estimate how long a planned run takes, then price that time in energy and money.
    -->

The ``#`` after ``<!--`` makes the Quarto visual editor highlight the comment. The body of a
block is YAML: a field is a name at the start of a line, and its value is the indented lines
below it, or the rest of its own line. ``write_block`` writes prose in YAML's folded form
(``Answer: >-``), so that a colon or a ``#`` inside a sentence is never read as YAML syntax.

The fields come from ``books/config/contract-template.yml``, which says what each one is for.
``docs/CONTRACT_BLOCKS.md`` is the guide for authors.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import yaml

from binder.topics.contracts.load_template import CHAPTER, FIELDS, FIXED_SECTIONS, is_listed

WIDTH = 96

_OPEN = re.compile(r"^<!-- # (CHAPTER|SECTION) CONTRACT[ \t]*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_FIELD = re.compile(r"^([A-Z][A-Za-z ]*):\s*(.*)$")
FOLDED = ">-"  # YAML folded text with no final newline
_FLOW = re.compile(r"^\[.*\]$")  # a YAML list written on one line, as Supplies is
_UNSAFE = re.compile(r": | #|^[-?:,\[\]{}#&*!|>'\"%@`]")  # text YAML would not read as plain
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
    closed: bool = True  # False if no line that is only --> ends it

    def text(self, name: str) -> str:
        """Return a prose field as one string."""
        return " ".join(self.fields.get(name, []))

    def items(self, name: str) -> list[str]:
        """Return a list field's entries. ``Teaches: none`` is an empty list."""
        found = self.fields.get(name, [])
        return [] if [entry.casefold() for entry in found] == ["none"] else found

    def value(self, name: str) -> str | list[str]:
        """Return a field in its own form: a list of entries, or one string."""
        return self.items(name) if is_listed(self.kind, name) else self.text(name)


@dataclass(frozen=True)
class Section:
    """A ``##`` heading of a chapter, with the contract block under it, if it has one."""

    line: int
    title: str
    identifier: str
    block: Block | None
    number: int = 0  # its number within the chapter, or 0 if the heading is unnumbered

    @property
    def is_fixed(self) -> bool:
        """True for the sections every chapter has, whose job the chapter template sets."""
        return self.title in FIXED_SECTIONS


@dataclass(frozen=True)
class ChapterContract:
    """What one chapter commits to: its own block, and one for each section, in order."""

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


def is_part_number(entry: str) -> bool:
    """True for the number of a part, as Supplies lists it. ``str.isdigit`` alone accepts ``²``."""
    return entry.isascii() and entry.isdigit() and int(entry) > 0


def read_blocks(lines: Sequence[str]) -> Iterator[Block]:
    """Yield each contract block, noting lines that are not part of a field.

    A block shown inside fenced code is an example, not a block.
    """
    code = in_fences(lines)
    end = 0  # the 1-based line where the last block ended
    for start, line in enumerate(lines, 1):
        opened = _OPEN.match(line)
        if not opened or start <= end or start - 1 in code:
            continue
        kind = opened[1]
        close = _closing_line(lines, start)
        if close is None:
            end = start
            problem = (start, "the block is never closed with a line that is only -->")
            yield Block(kind, start, end, problems=(problem,), closed=False)
            continue
        end = close + 1
        body = lines[start:close]
        fields, problems = _read_fields(kind, body, start + 1)
        problems += _as_yaml(body, fields, start)
        yield Block(kind, start, end, fields, tuple(problems))


def _closing_line(lines: Sequence[str], start: int) -> int | None:
    """Return the 0-based line that closes a block, or None if a heading or a block comes first."""
    for number in range(start, len(lines)):
        if lines[number].strip() == "-->":
            return number
        if _HEADING.match(lines[number]) or _OPEN.match(lines[number]):
            return None
    return None


def _read_fields(kind: str, body: Sequence[str], first: int) -> tuple[dict[str, list[str]], list[tuple[int, str]]]:
    """Return the fields of a block's body, and its problems. ``first`` is the body's first line."""
    fields: dict[str, list[str]] = {}
    problems: list[tuple[int, str]] = []
    name = ""  # the field that an indented line belongs to
    for number, line in enumerate(body, first):
        text = line.strip()
        named = _FIELD.match(line)
        if named:
            name, rest = named.groups()
            if name in fields:
                problems.append((number, f"{name} appears twice"))
            if _FLOW.match(rest) and is_listed(kind, name):
                fields[name] = [entry.strip() for entry in rest[1:-1].split(",") if entry.strip()]
            else:
                fields[name] = [rest] if rest and rest != FOLDED else []
        elif not text:
            continue
        elif not name or not line.startswith("  "):
            problems.append((number, f"not part of a field: {text[:40]!r}"))
        elif is_listed(kind, name) and (text == "-" or text.startswith("- ")):
            entry = text[1:].strip()
            fields[name].append("" if entry == FOLDED else entry)
        elif fields[name]:  # the line continues the entry or the sentence above it
            fields[name][-1] = f"{fields[name][-1]} {text}".strip()
        else:
            fields[name].append(text)
    return fields, problems


class _Strict(yaml.SafeLoader):
    """A YAML loader that refuses a key given twice."""


def _mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        if not isinstance(key_node, yaml.ScalarNode):
            raise yaml.constructor.ConstructorError(None, None, "a field name must be text", key_node.start_mark)
        key = loader.construct_object(key_node)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"{key} appears twice", key_node.start_mark)
        seen[key] = loader.construct_object(value_node, deep=True)
    return seen


_Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _plain(value: Any) -> str:
    """Return a YAML value as text on one line. A value left out is the empty string."""
    return "" if value is None else " ".join(str(value).split())


def _as_yaml(body: Sequence[str], fields: Mapping[str, list[str]], start: int) -> list[tuple[int, str]]:
    """Report a block body that a YAML reader would reject or read differently.

    ``body`` is the lines between the opening and closing lines; ``start`` is the 1-based
    line of the opening. A sentence holding ``: `` or `` #`` is the usual cause, and the
    folded form (``Field: >-``) is the cure.
    """
    try:
        loaded = yaml.load("\n".join(body), Loader=_Strict)  # noqa: S506 - a SafeLoader subclass
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        line = start + 1 + mark.line if mark else start
        why = getattr(error, "problem", None) or str(error).splitlines()[0]
        if "appears twice" in why:
            return []  # the field reader reports this with the field's name
        return [(line, f"is not valid YAML ({why}); write the value in the folded form, 'Field: >-'")]
    if not isinstance(loaded, dict):
        return [(start, "is not a set of YAML fields")] if fields else []
    out = []
    for name, value in loaded.items():
        mine = fields.get(str(name), [])
        if isinstance(value, list):
            same = [_plain(item) for item in value] == [_plain(item) for item in mine]
        else:
            same = _plain(value) == _plain(" ".join(mine))
        if not same:
            out.append((start, f"{name} reads differently as YAML; write it in the folded form, '{name}: >-'"))
    return out


def read_contract(text: str) -> ChapterContract:
    """Find a chapter's title, subtitle, body sections, and the block that belongs to each."""
    lines = text.split("\n")
    blocks = tuple(read_blocks(lines))
    by_line = {block.line: block for block in blocks}
    skipped = in_fences(lines).union(*(range(block.line - 1, block.end) for block in blocks))

    title, title_line = "", 0
    sections: list[Section] = []
    count = 0  # numbered sections so far
    for number, line in enumerate(lines, 1):
        heading = None if number - 1 in skipped else _HEADING.match(line)
        if not heading:
            continue
        level, words, attributes = len(heading[1]), heading[2], heading[3] or ""
        if level == 1 and not title_line:
            title, title_line = words, number
        elif level == 2:
            numbered = ".unnumbered" not in attributes
            count += numbered
            identifier = _ID.search(attributes)
            sections.append(
                Section(
                    line=number,
                    title=words,
                    identifier=identifier[1] if identifier else "",
                    block=by_line.get(_next_content(lines, number)),
                    number=count if numbered else 0,
                )
            )

    subtitle, subtitle_end = _read_subtitle(lines, skipped)
    chapter = by_line.get(_next_content(lines, subtitle_end)) if subtitle_end else None
    if chapter and chapter.kind != CHAPTER:
        chapter = None
    return ChapterContract(title, title_line, subtitle, subtitle_end, chapter, tuple(sections), blocks)


def _read_subtitle(lines: Sequence[str], skipped: set[int]) -> tuple[str, int]:
    """Return the text of the subtitle div and the line that closes it, or "" and 0."""
    for number, line in enumerate(lines):
        if number in skipped or not _SUBTITLE.match(line):
            continue
        close = next((n for n in range(number + 1, len(lines)) if _DIV_CLOSE.match(lines[n])), None)
        if close is not None:
            return " ".join(lines[number + 1 : close]).strip(), close + 1
    return "", 0


def _next_content(lines: Sequence[str], after: int) -> int:
    """Return the 1-based number of the first line with text after line ``after``."""
    for number in range(after, len(lines)):
        if lines[number].strip():
            return number + 1
    return 0


def write_block(kind: str, values: Mapping[str, str | Sequence[str]]) -> str:
    """Return the text of a block, with the template's fields in order and wrapped."""
    out = [f"<!-- # {kind} CONTRACT"]
    for name, rules in FIELDS[kind].items():
        value = values[name]
        if isinstance(value, str):
            out += [f"{name}: {FOLDED}", *_wrap(value, "  ")]
        elif rules["form"] == "refs":
            out.append(f"{name}: [{', '.join(str(entry) for entry in value)}]")
        elif not value:
            out.append(f"{name}: none")
        else:
            out.append(f"{name}:")
            for entry in value:
                if _UNSAFE.search(entry):  # the folded form keeps a colon or hash as text
                    out += [f"  - {FOLDED}", *_wrap(entry, "    ")]
                else:
                    out += _wrap(entry, "    ", first="  - ")
    return "\n".join([*out, "-->"])


def _wrap(text: str, indent: str, first: str | None = None) -> list[str]:
    """Wrap text at ``WIDTH``. A long name or a hyphenated word stays in one piece."""
    return textwrap.wrap(
        text,
        WIDTH,
        initial_indent=indent if first is None else first,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )
