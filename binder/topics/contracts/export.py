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
from binder.topics.contracts.blocks import Block, ChapterContract, read_contract
from binder.topics.contracts.load_template import LISTED, SPECS

_CHAPTER = re.compile(r"(?:^|/)(vol\d+)/(\d\d_[^/]+)/\2\.qmd$")


def load_volume_questions() -> dict[str, Any]:
    """Return the question each volume answers, and its answer in parts, by volume."""
    path = resolve_manifest_path(default_repo_root(), "volume_questions")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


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
            fields = questions.get(volume) or {}
            if not (fields.get("Question") and fields.get("Answer")):
                problems.append(f"books/config/volume-questions.yml: {volume} needs a Question and an Answer")
            volumes[volume] = {"fields": fields, "chapters": []}
        volumes[volume]["chapters"].append(contract_data(chapter, read_contract(page.text)))
    if not volumes:
        problems.append("no chapter found")
    return volumes, problems


def contract_data(name: str, contract: ChapterContract) -> dict[str, Any]:
    """Return a chapter's contract as plain data, for tools that show it in another form.

    ``fields`` has whatever fields the contract template gives a block, under their own names,
    so a field added to the template reaches every tool without a change here.
    """

    def values(block: Block) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for field_name in block.fields:
            form = SPECS[block.kind].get(field_name, {}).get("form")
            if form == "refs":
                found[field_name] = [int(entry) for entry in block.items(field_name)]
            else:
                found[field_name] = block.items(field_name) if form in LISTED else block.text(field_name)
        return found

    return {
        "chapter": name,
        "title": contract.title,
        "fields": values(contract.chapter) if contract.chapter else {},
        "sections": [
            {
                "number": section.number,
                "title": section.title,
                "id": section.identifier,
                "fields": values(section.block) if section.block else {},
            }
            for section in contract.sections
            if not section.is_fixed
        ],
    }


def contract_markdown(path: str, contract: ChapterContract) -> str:
    """Return a chapter's contract as a Markdown page: the argument, then each section's job."""
    page = [f"## {contract.title}", "", f"`{path}`", ""]
    if contract.subtitle:
        page += [f"**Question.** {contract.subtitle}", ""]  # the block's Question repeats it
    if contract.chapter:
        parts = contract.chapter.fields.get("Answer", [])
        if len(parts) > 1:
            page += ["**Answer.**", "", *(f"{n}. {part}" for n, part in enumerate(parts, 1)), ""]
        else:
            page += [f"**Answer.** {contract.chapter.text('Answer')}", ""]
        for name in ("Assumes", "Argument"):
            page += [f"**{name}.** {contract.chapter.text(name)}", ""]
        page += ["**Leaves out.** " + "; ".join(contract.chapter.items("Leaves out")), ""]
    number = 0
    for section in contract.sections:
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
