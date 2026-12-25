"""book_scope decides which changes are book inputs and what a PR builds."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location("book_scope", Path(__file__).with_name("book_scope.py"))
scope = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scope)
WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/book-validate-dev.yml"


@pytest.mark.parametrize("path,book", [
    ("books/vol1/a.qmd", True),
    ("bibs/references.bib", True),
    ("shared/config/site-head.html", True),
    ("binder/topics/refs/x.py", True),
    ("mlsysim/mlsysim/hardware/data/x.yaml", True),
    ("taxonomy/src/book/concept_graph.py", True),
    ("binder/tools/notation/build_notation.py", True),
    ("slides/tools/lectures.py", True),
    ("slides/vol1/deck.tex", True),
    ("studysheets/build.py", True),
    ("studysheets/vol1/01_introduction/introduction_studysheet.tex", True),
    ("some/new/top/level/file.txt", True),
    (".github/workflows/book-validate-dev.yml", True),
    (".github/workflows/book-build-container.yml", True),
    (".github/workflows/book-registry-pins.yml", False),
    ("docs/WORKFLOWS.md", False),
    (".github/scripts/flatten-vol-urls.sh", True),
    (".github/scripts/contributors/projects.json", False),
    (".github/scripts/contributors/update_contributors.py", False),
    (".pre-commit-config.yaml", True),
    ("tinytorch/requirements.txt", True),
    ("site/scripts/book_scope.py", True),
    ("site/scripts/index.py", False),
    ("staffml/app/x.ts", False),
    ("tinytorch/tito/main.py", False),
    ("mlsysim/vscode-ext/package.json", False),
    ("binder/vscode-ext/package.json", False),
    ("binder/postBuild", False),
    ("binder/requirements.txt", False),
    (".github/workflows/staffml-validate-dev.yml", False),
    ("README.md", False),
    ("binder/README.md", False),        # the contributors bot edits these in
    ("books/README.md", False),         # [skip ci] commits; see NON_BOOK_NAMES
    ("mlsysim/README.md", False),
    ("books/.all-contributorsrc", False),
    ("books/config/binder/rules/abbreviations.yaml", True),
    ("README/README_ja.md", True),
])
def test_book_inputs(path, book):
    assert scope.is_book_input(path) is book


@pytest.mark.parametrize("paths,target", [
    (["books/vol3/a.qmd"], "vol3"),
    (["studysheets/vol2/01_introduction/introduction_studysheet.tex"], "vol2"),
    (["books/vol3/a.qmd", "staffml/app/x.ts"], "vol3"),
    (["books/vol1/a.qmd", "books/vol2/b.qmd"], "all"),
    (["books/vol1/a.qmd", "binder/topics/refs/x.py"], "all"),
    (["books/config/_quarto-pdf-vol1.yml"], "all"),
    (["staffml/app/x.ts"], "all"),
    ([], "all"),
])
def test_pull_request_target(paths, target):
    assert scope.pull_request_target(paths) == target


def test_workflow_triggers_on_exactly_the_paths_book_scope_counts():
    on = yaml.safe_load(WORKFLOW.read_text())[True]
    for event in ("push", "pull_request"):
        assert on[event]["paths"] == scope.trigger_patterns(), event


@pytest.mark.parametrize("event,diff,target", [
    ("push", None, "all"),                              # never diffs: always all four
    ("push", ["books/vol1/a.qmd"], "all"),
    ("pull_request", ["books/vol1/a.qmd"], "vol1"),
    ("pull_request", None, "all"),                      # git could not say
])
def test_pushes_build_all_four_volumes(event, diff, target):
    # A per-volume push build leaves the other badges stale (shared concept
    # graph, cross-volume data); see book_scope's docstring.
    assert scope.build_target(event, "b" * 40, diff=lambda base: diff) == target


def test_the_workflow_asks_book_scope_for_its_target():
    text = WORKFLOW.read_text()
    assert text.count("book_scope.py build-target") == 1
    assert '--event "${{ github.event_name }}"' in text


@pytest.mark.parametrize("tip,diff,current", [
    ("a" * 40, None, True),
    ("c" * 40, ["README.md", ".all-contributorsrc", "books/README.md", "books/.all-contributorsrc", "binder/README.md", "slides/README.md"], True),
    ("c" * 40, ["books/vol3/x.qmd"], False),
    ("c" * 40, None, None),
    ("", None, None),
])
def test_publish_only_while_the_run_is_the_book_state_of_the_branch(monkeypatch, tip, diff, current):
    class Done:
        returncode = 0
        stdout = f"{tip}\trefs/heads/dev\n".encode() if tip else b""
    monkeypatch.setattr(scope, "_git", lambda *a: Done)
    assert scope.is_still_current("a" * 40, "dev", diff=lambda base, head: diff) is current


@pytest.fixture
def repo(tmp_path, monkeypatch):
    # Under a git hook GIT_DIR and GIT_INDEX_FILE point at the real repository;
    # without this the throwaway repo's setup would write to it.
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (tmp_path / "books/vol1").mkdir(parents=True)
    (tmp_path / "books/vol1/chapter.qmd").write_text("x" * 200)
    run("add", ".")
    run("commit", "-qm", "base")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    monkeypatch.chdir(tmp_path)
    return run, base


def test_a_move_reports_both_locations(repo, tmp_path):
    run, base = repo
    (tmp_path / "books/vol2").mkdir()
    run("mv", "books/vol1/chapter.qmd", "books/vol2/chapter.qmd")
    run("commit", "-qm", "move")
    assert sorted(scope.changed_paths(base)) == ["books/vol1/chapter.qmd", "books/vol2/chapter.qmd"]


def test_unusual_file_names_are_reported_exactly(repo, tmp_path):
    run, base = repo
    odd = "books/vol3/a name\nwith newline.qmd"
    (tmp_path / "books/vol3").mkdir()
    (tmp_path / odd).write_text("x")
    run("add", ".")
    run("commit", "-qm", "odd")
    assert scope.changed_paths(base) == [odd]


def test_unknown_base_means_git_cannot_say(repo):
    assert scope.changed_paths("0" * 40) is None
    assert scope.changed_paths("deadbeef" * 5) is None
