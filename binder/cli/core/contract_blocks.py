"""Read and write the contract blocks of a chapter.

A contract block is an HTML comment that states the outline the prose is written to. A
chapter has one under its subtitle, and each body section has one under its heading:

    ## The Training-Time Law {#sec-model-training-iron-law-a53f}

    <!-- # SECTION CONTRACT
    Question:
      How long does a training run take, and what does it cost?
    Answer:
      Time is the work of the run divided by the rate the machine delivers.
    Job:
      Turn the work of a run into time, energy, and cost.
    Teaches:
      - Training-time law
    Reader can:
      Estimate how long a run takes and what a gain in utilization saves.
    -->

The ``#`` after ``<!--`` makes the Quarto visual editor highlight the comment. The body of a
block is YAML: a field is a name at the start of a line, and its value is the indented lines
below it, or the rest of its own line. A prose value may be written in YAML's folded form
(``Job: >-``), which is how ``write_block`` writes it, so that a colon or a ``#`` inside a
sentence is never read as YAML syntax. ``docs/CONTRACT_BLOCKS.md`` explains what each field is for.

The fields of each block, their order, and the form each value takes are not written here.
They come from the outline template, ``books/config/outline-template.yml``,
so that all four volumes are held to one definition.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import yaml

from binder.cli.core.project_config import default_repo_root, resolve_manifest_path

CHAPTER, SECTION = "CHAPTER", "SECTION"
TEMPLATE_FILE = "books/config/outline-template.yml"
FORMS = ("question", "sentence", "prose", "list", "parts", "refs")
LISTED = ("list", "parts", "refs")  # forms whose value is a set of entries


def read_template(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return the outline template in the form the reader, writer, and check use.

    ``specs`` maps a block kind to its fields in order, each field to its rules.
    """
    specs: dict[str, dict[str, dict[str, Any]]] = {}
    for kind, key in ((CHAPTER, "chapter"), (SECTION, "section")):
        specs[kind] = {}
        for entry in data[key]["fields"]:
            if entry.get("form") not in FORMS:
                raise ValueError(f"{TEMPLATE_FILE}: {entry.get('name')!r} needs a form in {FORMS}")
            specs[kind][entry["name"]] = dict(entry)
    return {
        "specs": specs,
        "question": dict(data["chapter"].get("question") or {}),
        "exempt": tuple(data["section"].get("exempt") or ()),
        "outlined": tuple(data.get("outlined") or ()),
    }


def load_template() -> dict[str, Any]:
    """Read the outline template from the project."""
    path = resolve_manifest_path(default_repo_root(), "outline_template")
    return read_template(yaml.safe_load(path.read_text(encoding="utf-8")))


TEMPLATE = load_template()
SPECS: Mapping[str, Mapping[str, Mapping[str, Any]]] = TEMPLATE["specs"]
FIELDS: Mapping[str, tuple[str, ...]] = {kind: tuple(spec) for kind, spec in SPECS.items()}
OUTLINED: tuple[str, ...] = TEMPLATE["outlined"]


def expected_fields(kind: str, outlined: bool) -> tuple[str, ...]:
    """Return the fields a block of this kind must have, in order, in a volume of this state."""
    skip = "legacy" if outlined else "outlined"
    return tuple(name for name, rules in SPECS[kind].items() if rules.get("when") != skip)


def is_outlined(path: str) -> bool:
    """True if the chapter at this path is in a volume that carries the full outline."""
    return any(part in OUTLINED for part in str(path).split("/"))


OPTIONAL: Mapping[str, frozenset[str]] = {
    kind: frozenset(name for name, rules in spec.items() if rules.get("when"))
    for kind, spec in SPECS.items()
}
LISTS: Mapping[str, frozenset[str]] = {
    kind: frozenset(name for name, rules in spec.items() if rules["form"] in LISTED)
    for kind, spec in SPECS.items()
}
FIXED_SECTIONS: tuple[str, ...] = TEMPLATE["exempt"]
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
                rest = named[2]
                if _FLOW.match(rest) and name in LISTS.get(opened[1], ()):
                    fields[name] = [entry.strip() for entry in rest[1:-1].split(",") if entry.strip()]
                else:
                    fields[name] = [rest] if rest and rest != FOLDED else []
            elif not line.strip():
                continue
            elif not name or not line.startswith("  "):
                problems.append((number, f"not part of a field: {line.strip()[:40]!r}"))
            elif name in LISTS.get(opened[1], ()) and line.strip().startswith("- "):
                entry = line.strip()[2:].strip()
                fields[name].append("" if entry == FOLDED else entry)
            elif fields[name]:
                fields[name][-1] = (fields[name][-1] + " " + line.strip()).strip()
            else:
                fields[name].append(line.strip())
        if number >= len(lines):
            problems.append((start, "the block is never closed with a line that is only -->"))
            number = len(lines) - 1
        else:
            problems += _as_yaml(lines[start:number], fields, start)
        number += 1
        yield Block(opened[1], start, number, fields, tuple(problems))


class _Strict(yaml.SafeLoader):
    """A YAML loader that refuses a key given twice."""


def _mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"{key} appears twice", key_node.start_mark)
        seen[key] = loader.construct_object(value_node, deep=True)
    return seen


_Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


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
            same = [" ".join(str(item).split()) for item in value] == [" ".join(item.split()) for item in mine]
        else:
            same = " ".join(str(value).split()) == " ".join(" ".join(mine).split())
        if not same:
            out.append((start, f"{name} reads differently as YAML; write it in the folded form, '{name}: >-'"))
    return out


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
        if name not in values and name in OPTIONAL[kind]:
            continue
        value = values[name]
        out.append(f"{name}:" if not isinstance(value, str) else f"{name}: {FOLDED}")
        whole = {"break_long_words": False, "break_on_hyphens": False}  # a name stays in one piece
        if isinstance(value, str):
            out += textwrap.wrap(value, WIDTH, initial_indent="  ", subsequent_indent="  ", **whole)
        elif SPECS[kind][name]["form"] == "refs":
            out[-1] += " [" + ", ".join(str(item) for item in value) + "]"
        elif not value:
            out[-1] += " none"
        else:
            for item in value:
                if _UNSAFE.search(item):  # the folded form keeps a colon or hash as text
                    out.append(f"  - {FOLDED}")
                    out += textwrap.wrap(item, WIDTH, initial_indent="    ", subsequent_indent="    ", **whole)
                else:
                    out += textwrap.wrap(item, WIDTH, initial_indent="  - ", subsequent_indent="    ", **whole)
    return "\n".join([*out, "-->"])


def render_outline(path: str, outline: Outline) -> str:
    """Return a chapter's contract as a Markdown page: the argument, then each section's job."""
    page = [f"## {outline.title}", "", f"`{path}`", ""]
    if outline.subtitle:
        page += [f"**Question.** {outline.subtitle}", ""]  # the block's Question repeats it
    if outline.chapter:
        parts = outline.chapter.fields.get("Answer", [])
        if len(parts) > 1:
            page += ["**Answer.**", "", *(f"{n}. {part}" for n, part in enumerate(parts, 1)), ""]
        else:
            page += [f"**Answer.** {outline.chapter.text('Answer')}", ""]
        for name in ("Assumes", "Argument"):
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
            if section.block.text("Question"):
                page[-1] += f": *{section.block.text('Question')}*"
            for name in ("Answer", "Supplies", "Builds", "Job"):
                shown = ", ".join(section.block.fields.get(name, [])) if name == "Supplies" else section.block.text(name)
                if shown:
                    page.append(f"   - {name}: {('part ' if name == 'Supplies' else '') + shown}")
            page += [
                f"   - Teaches: {teaches}",
                f"   - Reader can: {section.block.text('Reader can')}",
            ]
        else:
            page.append("   - (no contract block)")
    return "\n".join(page) + "\n"
