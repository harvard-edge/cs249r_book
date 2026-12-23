"""Workflows name only files that exist.

A trigger for a file that has moved never fires, and a test step for one fails only on
GitHub, where nobody sees it until after a push.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
# TinyTorch has its own binder/ folder, for mybinder.org.
_BINDER_FILE = re.compile(r"(?<![\w./-])binder/[\w./*-]+\.(?:py|lua|sh|json|yml|yaml|txt)\b")


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_every_binder_file_in_a_workflow_exists(workflow):
    if workflow.name.startswith("tinytorch-"):
        pytest.skip("its binder/ folder is tinytorch/binder/")
    named = set(_BINDER_FILE.findall(workflow.read_text(encoding="utf-8")))
    assert not sorted(path for path in named if not any(ROOT.glob(path)))
