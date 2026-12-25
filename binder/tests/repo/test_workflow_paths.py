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
# Paths that start with binder/, .github/scripts/, or studysheets/ in non-comment workflow YAML.
_BINDER_PATH = re.compile(r"(?<![\w./-])(?:\./)?(binder/[\w./*-]*[\w*])")
_GITHUB_SCRIPT_PATH = re.compile(
    r"(?<![\w.-])(?:\$\{\{\s*github\.workspace\s*\}\}/|\./|/)?(\.github/scripts/[\w./*-]*[\w*/])"
)
_STUDYSHEETS_PATH = re.compile(r"(?<![\w./-])(?:\./)?(studysheets/[\w./*-]*[\w*])(?![\w./*$-])")
_WORKFLOW_SUBDIR_REF = re.compile(r"(?<![\w.-])\.github/workflows/[^/\s'\"*]+/")
# Written by a build, deployed to gh-pages / site/_build, or created by an earlier step, so not in the repository.
_GENERATED = (
    "binder/vscode-ext/node_modules",
    "binder/tools/notation/node_modules",
    "studysheets/_build",
    "studysheets/index.html",
    "studysheets/release-manifest.json",
)


def _path_exists(pattern: str) -> bool:
    clean = pattern.rstrip("/")
    return (ROOT / clean).exists() or any(ROOT.glob(clean))


def _is_bytecode_only_dir(entry: Path) -> bool:
    return entry.is_dir() and all(
        f.suffix in (".pyc", ".pyo") for f in entry.rglob("*") if f.is_file()
    )


def test_workflows_directory_contains_only_yaml_files():
    """Keep helper scripts and data files out of .github/workflows/."""
    unexpected = sorted(
        entry.name
        for entry in WORKFLOWS_DIR.iterdir()
        if not (entry.is_file() and entry.suffix == ".yml") and not _is_bytecode_only_dir(entry)
    )
    assert not unexpected, f"Non-workflow entries in .github/workflows/: {unexpected}"


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_every_binder_path_in_a_workflow_exists(workflow):
    lines = workflow.read_text(encoding="utf-8").splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    named = {path for path in _BINDER_PATH.findall(code) if not path.startswith(_GENERATED)}
    assert not sorted(path for path in named if not _path_exists(path))


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_every_github_script_and_studysheets_path_in_a_workflow_exists(workflow):
    lines = workflow.read_text(encoding="utf-8").splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    assert not _WORKFLOW_SUBDIR_REF.findall(code), (
        f"{workflow.name} references a subdirectory inside .github/workflows/"
    )
    script_paths = set(_GITHUB_SCRIPT_PATH.findall(code))
    sheet_paths = {p for p in _STUDYSHEETS_PATH.findall(code) if not p.startswith(_GENERATED)}
    missing = sorted(p for p in (script_paths | sheet_paths) if not _path_exists(p))
    assert not missing, f"{workflow.name} references missing path(s): {missing}"
