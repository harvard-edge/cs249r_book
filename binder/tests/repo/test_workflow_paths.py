"""Workflows name only files that exist.

A trigger for a file that has moved never fires, and a test step for one fails only on
GitHub, where nobody sees it until after a push.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
# A path that starts with binder/, up to a space, a quote, or a shell character.
_BINDER_PATH = re.compile(r"(?<![\w./-])(?:\./)?(binder/[\w./*-]*[\w*])")
# Written by a build or by an earlier step, so not in the repository.
_GENERATED = ("binder/vscode-ext/node_modules", "binder/tools/notation/node_modules")


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_every_binder_path_in_a_workflow_exists(workflow):
    lines = workflow.read_text(encoding="utf-8").splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    named = {path for path in _BINDER_PATH.findall(code) if not path.startswith(_GENERATED)}
    assert not sorted(path for path in named if not any(ROOT.glob(path)))
