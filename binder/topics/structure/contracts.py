"""A chapter states its outline in contract blocks, and they agree with its concept map.

The chapter block sits under the subtitle and says why the chapter has its sections. Each
body section then opens with a block that says what the section is for, which of the
chapter's owned concepts it teaches, and what a reader can do afterward.

Bad: a body section with no block, a block that teaches a concept the chapter does not own,
or a first-order concept that no section teaches.

Good:

    ## The Training-Time Law {#sec-model-training-iron-law-a53f}

    <!-- # SECTION CONTRACT
    Job:
      Turn the work of a run into time, energy, and cost.
    Teaches:
      - Training-time law
    Reader can:
      Estimate how long a run takes and what a gain in utilization saves.
    -->

Purpose, Fallacies and Pitfalls, Summary, and Historical Perspective and Further Reading
take no block: the chapter template sets their job. A chapter with no blocks at all is
reported once, so that the rule can be adopted one chapter at a time with ``--strict``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from typing import Any, Iterator, Mapping

from binder.cli.core.concept_maps import read_concept_map
from binder.cli.core.contract_blocks import (
    CHAPTER,
    FIELDS,
    OPTIONAL,
    SPECS,
    TEMPLATE,
    SECTION,
    WIDTH,
    Block,
    Outline,
    read_outline,
)
from binder.topics.check import Check, Finding, Page

_CHAPTER = re.compile(r"vol\d+/\d\d_[^/]+/\d\d_[^/]+\.qmd$")
_BANNED = (
    (re.compile(r"--"), "a double hyphen, which ends an HTML comment early in some readers"),
    (re.compile(r"(?<![\w.])@[A-Za-z]"), "a cross-reference or citation; a contract names no source"),
    (re.compile(r"\{python\}|`"), "code; a contract holds no computed value"),
    (re.compile(r"\$"), "math; a contract holds no formula"),
)
_Problems = Iterator[tuple[int, str]]


def find(page: Page, *, strict: bool = False) -> Iterator[Finding]:
    """Report missing, misplaced, and malformed contract blocks of a chapter."""
    if not _CHAPTER.search(page.path.replace("\\", "/")):
        return
    outline = read_outline(page.text)
    if not outline.blocks:
        if strict:
            yield _finding(1, "the chapter has no contract blocks")
        return
    problems = [
        *_placement(outline),
        *_shape(outline, page.lines),
        *_questions(outline),
        *_concepts(outline, page),
    ]
    for line, message in sorted(problems):
        yield _finding(line, message)


def _finding(line: int, message: str) -> Finding:
    """Describe one problem."""
    return Finding(line, "contract_block", message)


def _placement(outline: Outline) -> _Problems:
    """Report blocks that are missing or in the wrong place."""
    placed = {id(section.block) for section in outline.sections if section.block}
    if not outline.subtitle_end:
        yield outline.title_line or 1, "no closed ::: {.chapter-subtitle} div for the chapter contract to follow"
    elif outline.chapter is None:
        yield outline.title_line or 1, "no chapter contract directly under the subtitle"
    else:
        placed.add(id(outline.chapter))
    for section in outline.sections:
        block = section.block
        if section.is_fixed:
            if block:
                yield block.line, f"{section.title!r} takes no contract; the template sets its job"
        elif block is None:
            yield section.line, f"section {section.title!r} has no contract under its heading"
        elif block.kind != SECTION:
            yield block.line, "a chapter contract under a section heading"
    for block in outline.blocks:
        if id(block) not in placed:
            yield block.line, "a contract that follows neither the subtitle nor a ## heading"


def _shape(outline: Outline, lines: list[str]) -> _Problems:
    """Report blocks whose fields are missing, out of order, empty, or unreadable."""
    for block in outline.blocks:
        yield from block.problems
        expected = FIELDS[block.kind]
        optional = OPTIONAL[block.kind]
        present = tuple(name for name in expected if name in block.fields or name not in optional)
        if tuple(block.fields) != present:
            needed = ", ".join(name for name in expected if name not in optional)
            extra = f" (optional: {', '.join(n for n in expected if n in optional)})" if optional else ""
            yield block.line, f"fields must be {needed}, in that order{extra}"
        for name in expected:
            if name in block.fields and not block.fields[name]:
                yield block.line, f"{name} is empty"
            elif name in block.fields:
                rules = SPECS[block.kind][name]
                value = " ".join(block.fields[name])
                for message in _form(name, value, rules):
                    yield block.line, message
        for number in range(block.line, min(block.end - 1, len(lines))):
            line = lines[number]
            if len(line) > WIDTH + 4:
                yield number + 1, f"line is longer than {WIDTH + 4} characters"
            for pattern, why in _BANNED:
                if pattern.search(line):
                    yield number + 1, f"contains {why}"


_END = re.compile(r"[.?!](?=\s|$)")


def _form(name: str, value: str, rules: Mapping[str, Any]) -> Iterator[str]:
    """Report a value that does not have the form the outline template gives its field."""
    form = rules.get("form")
    limit = rules.get("max_words")
    if limit and form != "list" and len(value.split()) > limit:
        yield f"{name} is longer than {limit} words"
    if form in ("question", "sentence"):
        ends = _END.findall(value)
        mark = "?" if form == "question" else "."
        kind = "question" if form == "question" else "sentence"
        if not value.rstrip().endswith(mark):
            yield f"{name} must be one {kind} that ends with {mark!r}"
        elif len(ends) != 1:
            yield f"{name} must be one {kind}, not {len(ends)}"


def _questions(outline: Outline) -> _Problems:
    """Report a subtitle that is not the chapter's question, and two sections that ask the same one."""
    rules = TEMPLATE["question"]
    if outline.subtitle and rules:
        for message in _form("the subtitle", outline.subtitle, rules):
            yield outline.title_line or 1, message
    asked: dict[str, str] = {}
    for section in outline.sections:
        block = section.block
        if block is None or section.is_fixed or "Question" not in block.fields:
            continue
        if not SPECS[SECTION]["Question"].get("unique_in_chapter"):
            continue
        key = " ".join(block.text("Question").casefold().split())
        if key and key in asked:
            yield block.line, f"asks the same question as {asked[key]!r}"
        asked.setdefault(key, section.title)


def _concepts(outline: Outline, page: Page) -> _Problems:
    """Report disagreement between what the sections teach and what the chapter owns."""
    if page.file is None:
        return
    maps = sorted(page.file.parent.glob("*_concepts.yml"))
    if not maps:
        return
    found = read_concept_map(maps[0])
    if not found.is_contract:
        return
    owned = set(found.owned)
    taught: Counter[str] = Counter()
    blocks: list[Block] = [s.block for s in outline.sections if s.block and not s.is_fixed]
    for block in blocks:
        for name in block.items("Teaches"):
            taught[name] += 1
            if name not in owned:
                yield block.line, f"teaches {name!r}, which the chapter's concept map does not own"
            elif taught[name] == 2:
                yield block.line, f"{name!r} already has a home in an earlier section"
    for name in found.names("primary_concepts"):
        if name not in taught:
            yield outline.title_line or 1, f"first-order concept {name!r} is taught by no section"


def _strict(page: Page) -> Iterator[Finding]:
    """Report chapters that have no blocks as well."""
    return find(page, strict=True)


def _with_options(options: Mapping[str, Any]) -> Check:
    """With ``--strict``, a chapter that has no blocks fails too."""
    return STRICT if options.get("strict") else CHECK


CHECK = Check(
    group="structure",
    name="contracts",
    report_name="contracts",
    description="Contract blocks are complete, well placed, and agree with the concept map",
    find=find,
    note="Contract blocks state each chapter's outline",
    guide="docs/CONTRACT_BLOCKS.md",
    with_options=_with_options,
)
STRICT = replace(CHECK, find=_strict)
