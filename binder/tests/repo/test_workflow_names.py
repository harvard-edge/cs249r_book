"""Workflows follow one naming pattern, so the Actions sidebar groups them by project.

The pattern is '<emoji> <Project> · <emoji> <What it does>'. See docs/WORKFLOWS.md.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = {path.name: yaml.safe_load(path.read_text(encoding="utf-8"))
             for path in sorted((ROOT / ".github" / "workflows").glob("*.yml"))}


def _starts_with_emoji(text: str) -> bool:
    mark, _, words = text.partition(" ")
    return bool(words) and not any(ch.isalnum() or ch.isascii() for ch in mark)


@pytest.mark.parametrize("name", WORKFLOWS)
def test_name_has_a_project_and_an_action(name):
    parts = WORKFLOWS[name]["name"].split(" · ")
    assert len(parts) == 2 and all(map(_starts_with_emoji, parts)), WORKFLOWS[name]["name"]


def test_names_are_unique():
    names = [workflow["name"] for workflow in WORKFLOWS.values()]
    assert len(names) == len(set(names))


def test_each_project_uses_one_emoji():
    marks = {}
    for workflow in WORKFLOWS.values():
        mark, _, project = workflow["name"].split(" · ")[0].partition(" ")
        marks.setdefault(project, set()).add(mark)
    assert not {project: found for project, found in marks.items() if len(found) > 1}


@pytest.mark.parametrize("name", WORKFLOWS)
def test_every_job_has_a_name(name):
    assert not [job for job, body in WORKFLOWS[name]["jobs"].items() if "name" not in body]


@pytest.mark.parametrize("name", WORKFLOWS)
def test_a_workflow_that_waits_for_another_names_one_that_exists(name):
    triggers = WORKFLOWS[name].get(True) or {}  # YAML reads the key `on` as True
    waits_for = ((triggers.get("workflow_run") or {}) if isinstance(triggers, dict) else {}).get("workflows", [])
    known = {workflow["name"] for workflow in WORKFLOWS.values()} | {"pages-build-deployment"}
    assert not set(waits_for) - known


@pytest.mark.parametrize("name", WORKFLOWS)
def test_the_repository_name_is_not_spelled_out(name):
    """A rename could not reach it, so the Repository Name Sync workflow fails on it."""
    slug = (ROOT / ".github" / "repository").read_text(encoding="utf-8").split()[-1]
    text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    assert not re.search(re.escape(slug) + r"(?![\w-])", text)  # cs249r_book_dev is another repository
