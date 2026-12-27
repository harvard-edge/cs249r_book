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
from binder.topics.check import Check, Finding, Page
from binder.topics.contracts.blocks import WIDTH, Block, ChapterContract, read_contract
from binder.topics.contracts.load_template import (
    FIELDS,
    SECTION,
    SPECS,
    TEMPLATE,
    expected_fields,
    is_outlined,
)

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
    contract = read_contract(page.text)
    if not contract.blocks:
        if strict:
            yield _finding(1, "the chapter has no contract blocks")
        return
    outlined = is_outlined(page.path.replace("\\", "/"))
    problems = [
        *_placement(contract),
        *_shape(contract, page.lines, outlined),
        *_questions(contract),
        *(_adds_up(contract) if outlined else ()),
        *_concepts(contract, page),
    ]
    for line, message in sorted(problems):
        yield _finding(line, message)


def _finding(line: int, message: str) -> Finding:
    """Describe one problem."""
    return Finding(line, "contract_block", message)


def _placement(contract: ChapterContract) -> _Problems:
    """Report blocks that are missing or in the wrong place."""
    placed = {id(section.block) for section in contract.sections if section.block}
    if not contract.subtitle_end:
        yield contract.title_line or 1, "no closed ::: {.chapter-subtitle} div for the chapter contract to follow"
    elif contract.chapter is None:
        yield contract.title_line or 1, "no chapter contract directly under the subtitle"
    else:
        placed.add(id(contract.chapter))
    for section in contract.sections:
        block = section.block
        if section.is_fixed:
            if block:
                yield block.line, f"{section.title!r} takes no contract; the template sets its job"
        elif block is None:
            yield section.line, f"section {section.title!r} has no contract under its heading"
        elif block.kind != SECTION:
            yield block.line, "a chapter contract under a section heading"
    for block in contract.blocks:
        if id(block) not in placed:
            yield block.line, "a contract that follows neither the subtitle nor a ## heading"


def _shape(contract: ChapterContract, lines: list[str], outlined: bool = False) -> _Problems:
    """Report blocks whose fields are missing, out of order, empty, or unreadable.

    In a volume that carries the full outline, a block has exactly the outline's fields. In
    the others it has the earlier fields and may already carry the outline's.
    """
    for block in contract.blocks:
        yield from block.problems
        needed = expected_fields(block.kind, outlined)
        allowed = needed if outlined else FIELDS[block.kind]
        present = tuple(name for name in allowed if name in block.fields or name in needed)
        if tuple(block.fields) != present:
            optional = [name for name in allowed if name not in needed]
            extra = f" (optional: {', '.join(optional)})" if optional else ""
            missing = "".join(_guide(block.kind, name) for name in needed if name not in block.fields)
            yield block.line, f"fields must be {', '.join(needed)}, in that order{extra}{missing}"
        for name in FIELDS[block.kind]:
            if name in block.fields and not block.fields[name]:
                yield block.line, f"{name} is empty{_guide(block.kind, name)}"
            elif name in block.fields:
                rules = SPECS[block.kind][name]
                guide = _guide(block.kind, name)
                for message in _form(name, block.fields[name], rules, outlined):
                    yield block.line, message + guide
                    guide = ""  # said once for each field
        for number in range(block.line, min(block.end - 1, len(lines))):
            line = lines[number]
            if len(line) > WIDTH + 4:
                yield number + 1, f"line is longer than {WIDTH + 4} characters"
            for pattern, why in _BANNED:
                if pattern.search(line):
                    yield number + 1, f"contains {why}"


def _guide(kind: str, name: str) -> str:
    """Return the template's guidance for a field, to follow a message about it."""
    return f". {name} should give {SPECS[kind][name]['guide']}"


_END = re.compile(r"[.?!](?=\s|$)")


def _form(name: str, entries: str | list[str], rules: Mapping[str, Any], outlined: bool = False) -> Iterator[str]:
    """Report a value that does not have the form the contract template gives its field."""
    form = rules.get("form")
    limit = rules.get("max_words")
    if isinstance(entries, str):
        entries = [entries]
    if form == "refs":
        if not all(entry.isdigit() and int(entry) > 0 for entry in entries):
            yield f"{name} must list part numbers, as [1] or [1, 3]"
        return
    if form == "parts":
        if not outlined and len(entries) == 1:
            return  # a chapter Answer still written as prose, in a volume not yet outlined
        low, high = rules.get("min_items", 1), rules.get("max_items", len(entries))
        if not low <= len(entries) <= high:
            yield f"{name} must have {low} to {high} numbered parts, not {len(entries)}"
        for number, entry in enumerate(entries, 1):
            for message in _form(f"{name} part {number}", entry, {"form": "sentence", "max_words": limit}):
                yield message
        return
    value = " ".join(entries)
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


def _questions(contract: ChapterContract) -> _Problems:
    """Report a subtitle that is not the chapter's question, and two sections that ask the same one."""
    rules = TEMPLATE["question"]
    if contract.subtitle and rules:
        for message in _form("the subtitle", contract.subtitle, rules):
            yield contract.title_line or 1, message
    if contract.chapter and "Question" in contract.chapter.fields:
        if contract.chapter.text("Question").split() != contract.subtitle.split():
            yield contract.chapter.line, "Question must repeat the subtitle word for word"
    asked: dict[str, str] = {}
    for section in contract.sections:
        block = section.block
        if block is None or section.is_fixed or "Question" not in block.fields:
            continue
        if not SPECS[SECTION]["Question"].get("unique_in_chapter"):
            continue
        key = " ".join(block.text("Question").casefold().split())
        if key and key in asked:
            yield block.line, f"asks the same question as {asked[key]!r}"
        asked.setdefault(key, section.title)


def _adds_up(contract: ChapterContract) -> _Problems:
    """Report a part of the chapter's Answer that no section supplies, and a section that supplies none.

    2026-12-26: this is the mechanical half of "the sections add up to the chapter's
    answer". Whether a section really establishes the part it names is an editor's call.
    """
    if contract.chapter is None:
        return
    parts = len(contract.chapter.fields.get("Answer", []))
    supplied: set[int] = set()
    for section in contract.sections:
        block = section.block
        if block is None or section.is_fixed:
            continue
        named = [int(entry) for entry in block.fields.get("Supplies", []) if entry.isdigit()]
        if not named:
            yield block.line, "supplies no part of the chapter's Answer"
        for number in named:
            if number > parts:
                yield block.line, f"supplies part {number}, but the chapter's Answer has {parts} parts"
        supplied.update(named)
    for number in range(1, parts + 1):
        if number not in supplied:
            yield contract.chapter.line, f"part {number} of the Answer is supplied by no section"


def _concepts(contract: ChapterContract, page: Page) -> _Problems:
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
    blocks: list[Block] = [s.block for s in contract.sections if s.block and not s.is_fixed]
    for block in blocks:
        for name in block.items("Teaches"):
            taught[name] += 1
            if name not in owned:
                yield block.line, f"teaches {name!r}, which the chapter's concept map does not own"
            elif taught[name] == 2:
                yield block.line, f"{name!r} already has a home in an earlier section"
    for name in found.names("primary_concepts"):
        if name not in taught:
            yield contract.title_line or 1, f"first-order concept {name!r} is taught by no section"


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
