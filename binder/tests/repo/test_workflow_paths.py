"""Workflows name only files that exist.

A trigger for a file that has moved never fires, and a test step for one fails only on
GitHub, where nobody sees it until after a push.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
WORKFLOWS = sorted(WORKFLOWS_DIR.glob("*.yml"))
# A path that starts with binder/ or .github/scripts/, up to a space, a quote, or a shell character.
_BINDER_PATH = re.compile(r"(?<![\w./-])(?:\./)?(binder/[\w./*-]*[\w*])")
_GITHUB_SCRIPT_PATH = re.compile(
    r"(?<![\w.-])(?:\$\{\{\s*github\.workspace\s*\}\}/|\./)?(\.github/scripts/[\w./*-]*[\w*])"
)
# Written by a build or by an earlier step, so not in the repository.
_GENERATED = ("binder/vscode-ext/node_modules", "binder/tools/notation/node_modules")


def test_workflows_directory_contains_only_yaml_files():
    """Keep helper scripts and data files out of .github/workflows/."""
    unexpected = sorted(
        entry.name
        for entry in WORKFLOWS_DIR.iterdir()
        if not (entry.is_file() and entry.suffix == ".yml")
    )
    assert not unexpected, f"Non-workflow entries in .github/workflows/: {unexpected}"


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_every_binder_path_in_a_workflow_exists(workflow):
    lines = workflow.read_text(encoding="utf-8").splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    named = {path for path in _BINDER_PATH.findall(code) if not path.startswith(_GENERATED)}
    assert not sorted(path for path in named if not any(ROOT.glob(path)))


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_every_github_script_path_in_a_workflow_exists(workflow):
    lines = workflow.read_text(encoding="utf-8").splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    named = set(_GITHUB_SCRIPT_PATH.findall(code))
    assert not sorted(path for path in named if not any(ROOT.glob(path)))
