"""`check cli --scope binder-canonical` and `--scope volume-entrypoints`."""

from pathlib import Path

import pytest

from binder.topics.selfcheck import entry_points, hooks

ROOT = Path(__file__).resolve().parents[4]
CONFIG = """\
repos:
- repo: {repo}
  hooks:
  - id: {name}
    entry: {entry}
    files: {files}
"""


def _faults(repo="local", name="units", entry="python3 lint.py", files="^books/"):
    return list(hooks.faults(CONFIG.format(repo=repo, name=name, entry=entry, files=files)))


def test_a_hook_for_the_book_that_runs_a_script():
    (found,) = _faults()
    assert found.code == "BINDER-CANON-001" and found.line == 4
    assert "'python3 lint.py'" in found.message


@pytest.mark.parametrize(
    "hook",
    [
        {"entry": "./binder/binder check units"},
        {"files": "^mlsysim/"},
        {"repo": "https://github.com/codespell-project/codespell"},
        {"name": "taxonomy-check"},
    ],
)
def test_hooks_that_are_fine(hook):
    assert not _faults(**hook)


def test_the_hooks_of_this_repository_are_fine(tmp_path):
    assert not list(hooks.find_in_repo(ROOT))
    assert [finding.code for _, finding in hooks.find_in_repo(tmp_path)] == ["BINDER-CANON-000"]


def test_entry_points_runs_its_tests(monkeypatch):
    commands = []

    def run_python(root, *arguments):
        commands.append(arguments)
        return False, "1 failed"

    monkeypatch.setattr(entry_points, "run_python", run_python)
    ((path, finding),) = entry_points.find_in_repo(ROOT)
    assert path == entry_points.TESTS[0] and finding.code == "BINDER-INDEX-001"
    assert finding.context == "1 failed"
    assert commands == [("-m", "pytest", *entry_points.TESTS, "-q")]
    assert all((ROOT / name).is_file() for name in entry_points.TESTS)
