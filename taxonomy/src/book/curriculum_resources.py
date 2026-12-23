"""Keep authored goal companions separate from nearby practice activities."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from .concept_graph import SITE_URL, ConceptGraphError, companion_resources


def resources_for_chapter(root: Path, chapter: dict) -> dict[str, list[dict]]:
    """Retain the authored goal keys, release status, and validated source URLs."""
    result = {}
    for goal in chapter["owned"]:
        for item in companion_resources(root, chapter, goal):
            result.setdefault(goal, []).append(
                {
                    "kind": item["kind"],
                    "label": f"{item['title']} ({item['status'].replace('-', ' ')})",
                    "url": item["url"],
                    "basis": "Linked by chapter author",
                }
            )
    return result


# Quarto drops hidden cell labels. Link only to a rendered callout that uses
# a named output of a labeled calculation in the same section.
_BLOCK = re.compile(
    r"^#{1,6} |<!--.*?-->|^(`{3,}|~{3,})([^\n]*)\n(.*?)^\1[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_CALLOUT = re.compile(
    r'^(:{3,}) +\{#([\w-]+) \.callout-(checkpoint|notebook) title="([^"\n]+)"\}\n'
    r"(.*?)^\1[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def _local_content(section: str) -> tuple[str, set[str]]:
    """Stop before any child heading, ignoring headings and callouts in code."""
    outputs = set()
    chunks = []
    start = 0
    for block in _BLOCK.finditer(section):
        chunks.append(section[start : block.start()])
        if block[0].startswith("#"):
            break
        start = block.end()
        if block[2] != "{python}" or not re.search(
            r"^#\| label: [\w-]+$", block[3], re.MULTILINE
        ):
            continue
        try:
            nodes = ast.parse(block[3]).body
        except SyntaxError:
            continue
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                outputs.update(
                    f"{node.name}.{target.id}"
                    for stmt in node.body
                    if isinstance(stmt, ast.Assign)
                    for target in stmt.targets
                    if isinstance(target, ast.Name)
                    and target.id.endswith(("_str", "_math", "_eq", "_frac"))
                )
    else:
        chunks.append(section[start:])
    return "\n".join(chunks), outputs


def section_resources(chapter: dict) -> dict[str, list[dict]]:
    """Index anchored practice and worked examples by their exact section."""
    result = {}
    url = chapter["url"]
    if not (
        re.fullmatch(r"vol[1-4]/[\w-]+", chapter["id"])
        and re.fullmatch(rf"{re.escape(SITE_URL)}/{chapter['id']}/[\w-]+\.html", url)
    ):
        raise ConceptGraphError(f"Invalid chapter URL: {url}")
    used = set()
    for anchor, section in chapter["sections"].items():
        heading, _, body = section.partition("\n")
        content, outputs = _local_content(body)
        exercises = re.fullmatch(r"#{2,6} Exercises \{#(sec-[\w-]+)\}", heading)
        if (
            exercises
            and exercises[1] == anchor
            and re.search(
                r"^(?:\*\*\d+\. |\d+\. \*\*|\*\*Problem \d+ )", content, re.MULTILINE
            )
        ):
            result[anchor] = [
                {
                    "kind": "exercise",
                    "label": "Exercises",
                    "url": f"{url}#{anchor}",
                    "basis": "In the cited section",
                }
            ]
        for _, target, kind, title, text in _CALLOUT.findall(content):
            if target in used or target in chapter["sections"]:
                raise ConceptGraphError(f"Ambiguous callout anchor: {url}#{target}")
            used.add(target)
            if kind == "checkpoint" and target.startswith("chk-"):
                kind, title = "exercise", f"Checkpoint · {title}"
            elif kind == "notebook" and target.startswith("nbk-"):
                if outputs.isdisjoint(re.findall(r"`\{python\} (\w+\.\w+)`", text)):
                    continue
                kind = "lego"
            else:
                continue
            result.setdefault(anchor, []).append(
                {
                    "kind": kind,
                    "label": title,
                    "url": f"{url}#{target}",
                    "basis": "In the cited section",
                }
            )
    return result
