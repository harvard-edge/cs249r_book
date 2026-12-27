"""Hand the contracts to a reader, as Markdown, or to another tool, as data.

``binder info contracts`` prints the first and ``binder info contracts --json`` the second.
A tool that shows contracts somewhere else uses the data and never parses a chapter itself.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import yaml

from binder.cli.core.project_config import default_repo_root, resolve_manifest_path
from binder.topics.check import Page
from binder.topics.contracts import check
from binder.topics.contracts.blocks import Block, ChapterContract, is_part_number, read_contract
from binder.topics.contracts.load_template import CHAPTER, FIELDS, SECTION

_CHAPTER = re.compile(r"(?:^|/)(vol\d+)/(\d\d_[^/]+)/\2\.qmd$")


def load_volume_questions() -> dict[str, Any]:
    """Return the question each volume answers, and its answer in parts, by volume."""
    path = resolve_manifest_path(default_repo_root(), "volume_questions")
    questions = yaml.safe_load(path.read_text(encoding="utf-8"))
    return questions if isinstance(questions, dict) else {}


def volumes_data(pages: Iterable[Page]) -> tuple[dict[str, Any], list[str]]:
    """Return the contracts of these chapters by volume, and what is wrong with them.

    Every chapter goes through the contracts check, so a tool that reads the data needs no
    rules of its own. The data is fit to use only when the list of problems is empty.
    """
    questions = load_volume_questions()
    volumes: dict[str, Any] = {}
    problems: list[str] = []
    for page in pages:
        found = _CHAPTER.search(page.path.replace("\\", "/"))
        if not found:
            continue
        volume, chapter = found.groups()
        problems += [f"{page.path}:{item.line}: {item.message}" for item in check.find(page, strict=True)]
        if volume not in volumes:
            fields = questions.get(volume)
            problems += [
                f"books/config/volume-questions.yml: {volume}: {problem}" for problem in check.volume_problems(fields)
            ]
            volumes[volume] = {"fields": fields, "chapters": []}
        volumes[volume]["chapters"].append(contract_data(chapter, read_contract(page.text)))
    if not volumes:
        problems.append("no chapter found")
    return volumes, problems


def contract_data(name: str, contract: ChapterContract) -> dict[str, Any]:
    """Return a chapter's contract as plain data, for tools that show it in another form."""
    return {
        "chapter": name,
        "title": contract.title,
        "fields": _field_data(contract.chapter),
        "sections": [
            {
                "number": section.number,
                "title": section.title,
                "id": section.identifier,
                "fields": _field_data(section.block),
            }
            for section in contract.sections
            if not section.is_fixed
        ],
    }


def _field_data(block: Block | None) -> dict[str, Any]:
    """Return a block's fields under the template's names. Part numbers become integers."""
    if block is None:
        return {}
    data: dict[str, Any] = {}
    for name, rules in FIELDS[block.kind].items():
        if name in block.fields:
            value = block.value(name)
            is_numbers = rules["form"] == "refs" and all(is_part_number(entry) for entry in value)
            data[name] = [int(entry) for entry in value] if is_numbers else value
    return data


def contract_markdown(path: str, contract: ChapterContract) -> str:
    """Return a chapter's contract as a Markdown page: the chapter's fields, then each section's."""
    page = [f"## {contract.title}", "", f"`{path}`", ""]
    if contract.chapter:
        for name, rules in FIELDS[CHAPTER].items():
            if rules["form"] == "parts":
                parts = contract.chapter.items(name)
                page += [f"**{name}.**", "", *(f"{n}. {part}" for n, part in enumerate(parts, 1)), ""]
            else:
                page += [f"**{name}.** {_field_text(contract.chapter, name)}", ""]
    for section in contract.sections:
        if section.is_fixed:
            continue
        if section.block is None:
            page += [f"{section.number}. **{section.title}**", "   - (no contract block)"]
            continue
        page.append(f"{section.number}. **{section.title}**: *{section.block.text('Question')}*")
        page += [f"   - {name}: {_field_text(section.block, name)}" for name in FIELDS[SECTION] if name != "Question"]
    return "\n".join(page) + "\n"


def _field_text(block: Block, name: str) -> str:
    """Return a field on one line."""
    value = block.value(name)
    if isinstance(value, str):
        return value
    if FIELDS[block.kind][name]["form"] == "refs":
        return "part " + ", ".join(value)
    return "; ".join(value) or "none"
