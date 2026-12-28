"""Every chapter states its outline in contract blocks, and they agree with its concept map.

The chapter block sits under the subtitle and answers the question the subtitle asks. Each body
section then opens with a block that says what the section asks and answers, which parts of the
chapter's answer it supplies, which owned concepts it teaches, and what a reader can do afterward.

Bad: a body section with no block, a part of the chapter's answer that no section supplies, a
block that teaches a concept the chapter does not own, or a first-order concept with no home.

Good:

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

Purpose, Fallacies and Pitfalls, Summary, and Historical Perspective and Further Reading
take no block: the chapter template sets their job. A chapter with no blocks at all is
reported only with ``--strict``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from typing import Any, Iterator, Mapping

from binder.cli.core.concept_maps import read_concept_map
from binder.topics.check import Check, Finding, Page
from binder.topics.contracts.blocks import WIDTH, Block, ChapterContract, Section, is_part_number, read_contract
from binder.topics.contracts.load_template import FIELDS, SECTION, Rules

_CHAPTER = re.compile(r"vol\d+/\d\d_[^/]+/\d\d_[^/]+\.qmd$")
_BANNED = (
    (re.compile(r"--"), "a double hyphen, which ends an HTML comment early in some readers"),
    (re.compile(r"(?<![\w.])@[A-Za-z]"), "a cross-reference or citation; a contract names no source"),
    (re.compile(r"\{python\}|`"), "code; a contract holds no computed value"),
    (re.compile(r"\$"), "math; a contract holds no formula"),
)
_END = re.compile(r"[.?!](?=\s|$)")  # the end of a sentence or a question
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
    unclosed = [problem for block in contract.blocks if not block.closed for problem in block.problems]
    if unclosed:  # the rest of the chapter cannot be judged until these are closed
        for line, message in unclosed:
            yield _finding(line, message)
        return
    problems = [
        *_placement(contract),
        *_shape(contract, page.lines),
        *_questions(contract),
        *_adds_up(contract),
        *_concepts(contract, page),
    ]
    for line, message in sorted(problems):
        yield _finding(line, message)


def _finding(line: int, message: str) -> Finding:
    """Describe one problem."""
    return Finding(line, "contract_block", message)


def _placement(contract: ChapterContract) -> _Problems:
    """Report blocks that are missing or in the wrong place, and sections that cannot be linked to."""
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
    linked: dict[str, str] = {}
    for section in contract.sections:
        if section.is_fixed:
            continue
        if not section.identifier:
            yield section.line, f"section {section.title!r} has no {{#sec-...}} identifier to link to"
        elif section.identifier in linked:
            yield section.line, f"section {section.title!r} has the same identifier as {linked[section.identifier]!r}"
        linked.setdefault(section.identifier, section.title)
    for block in contract.blocks:
        if id(block) not in placed:
            yield block.line, "a contract that follows neither the subtitle nor a ## heading"


def _shape(contract: ChapterContract, lines: list[str]) -> _Problems:
    """Report blocks whose fields are missing, out of order, empty, or unreadable."""
    for block in contract.blocks:
        yield from block.problems
        fields = FIELDS[block.kind]
        if list(block.fields) != list(fields):
            missing = "".join(_guide(rules) for name, rules in fields.items() if name not in block.fields)
            unknown = "".join(f". {name!r} is not a field" for name in block.fields if name not in fields)
            yield block.line, f"fields must be {', '.join(fields)}, in that order{unknown}{missing}"
        for name, rules in fields.items():
            if name in block.fields:
                problems = list(_form(name, block.fields[name], rules))
                if problems:
                    problems[0] += _guide(rules)  # said once for each field
                yield from ((block.line, problem) for problem in problems)
        for number in range(block.line + 1, min(block.end, len(lines) + 1)):
            line = lines[number - 1]
            if len(line) > WIDTH + 4:
                yield number, f"line is longer than {WIDTH + 4} characters"
            for pattern, why in _BANNED:
                if pattern.search(line):
                    yield number, f"contains {why}"


def _guide(rules: Rules) -> str:
    """Return the template's guidance for a field, to follow a message about it."""
    return f". {rules['name']} should give {rules['guide']}"


def _form(name: str, entries: list[str], rules: Rules) -> Iterator[str]:
    """Report a value that does not have the form the template gives its field."""
    form = rules["form"]
    if not entries:
        yield f"{name} is empty"
    elif form == "refs":
        if not all(is_part_number(entry) for entry in entries):
            yield f"{name} must list part numbers, as [1] or [1, 3]"
    elif form == "parts":
        low, high = rules["min_items"], rules["max_items"]
        if not low <= len(entries) <= high:
            yield f"{name} must have {low} to {high} numbered parts, not {len(entries)}"
        for number, entry in enumerate(entries, 1):
            yield from _text_form(f"{name} part {number}", entry, "sentence", rules.get("max_words"))
    elif form == "list":
        if not all(entry.strip() for entry in entries):
            yield f"{name} has an empty entry"
    else:
        yield from _text_form(name, " ".join(entries), form, rules.get("max_words"))


def volume_problems(answered: Any) -> Iterator[str]:
    """Report a volume's Question and Answer that do not have the form of a chapter's.

    They may be longer, so the template's word limits do not apply. A volume also has a Brief,
    its answer in a sentence or two, and a Next line for each part that another part follows.
    """
    if not isinstance(answered, dict):
        yield "needs a Question and an Answer"
        return
    question, parts = answered.get("Question"), answered.get("Answer")
    if isinstance(question, str):
        yield from _text_form("Question", question, "question", None)
    else:
        yield "Question must be one question"
    if isinstance(parts, list) and len(parts) > 1 and all(isinstance(part, str) for part in parts):
        for number, part in enumerate(parts, 1):
            yield from _text_form(f"Answer part {number}", part, "sentence", None)
    else:
        yield "Answer must be a list of two or more sentences"
    if not _is_text(answered.get("Brief")):
        yield "needs a Brief, the answer in a sentence or two"
    lines = answered.get("Next")
    if not isinstance(lines, dict) or not all(_is_text(line) for line in lines.values()):
        yield "Next must give one line of text for each part it names"


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _text_form(name: str, text: str, form: str, max_words: int | None) -> Iterator[str]:
    """Report text that is too long, or that is not the one question or sentence it should be."""
    if max_words and len(text.split()) > max_words:
        yield f"{name} is longer than {max_words} words"
    if form == "prose":
        return
    mark = "?" if form == "question" else "."
    count = len(_END.findall(text))
    if not text.rstrip().endswith(mark):
        yield f"{name} must be one {form} that ends with {mark!r}"
    elif count != 1:
        yield f"{name} must be one {form}, not {count}"


def _questions(contract: ChapterContract) -> _Problems:
    """Report a chapter Question that is not the subtitle, and two sections that ask the same one."""
    if contract.chapter and "Question" in contract.chapter.fields:
        if contract.chapter.text("Question").split() != contract.subtitle.split():
            yield contract.chapter.line, "Question must repeat the subtitle word for word"
    asked: dict[str, str] = {}
    for section, block in _body(contract):
        question = " ".join(block.text("Question").casefold().split())
        if question in asked:
            yield block.line, f"asks the same question as {asked[question]!r}"
        elif question:
            asked[question] = section.title


def _body(contract: ChapterContract) -> Iterator[tuple[Section, Block]]:
    """Yield each body section that has a block, with its block."""
    for section in contract.sections:
        if section.block and not section.is_fixed:
            yield section, section.block


def _adds_up(contract: ChapterContract) -> _Problems:
    """Report a part of the chapter's Answer that no section supplies, and a section that supplies none.

    Whether a section really establishes the part it names is an editor's call.
    """
    if contract.chapter is None:
        return
    parts = len(contract.chapter.fields.get("Answer", []))
    supplied: set[int] = set()
    for _, block in _body(contract):
        named = [int(entry) for entry in block.fields.get("Supplies", []) if is_part_number(entry)]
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
    for _, block in _body(contract):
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
