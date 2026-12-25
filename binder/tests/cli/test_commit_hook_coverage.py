"""Every check that runs by default also runs on the commits that can break it."""

import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from binder.cli.commands import _precommit_runner as runner
from binder.topics.registry import CHECKS

ROOT = Path(__file__).resolve().parents[3]
CONFIG = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
HOOKS = {hook["id"]: hook for repo in CONFIG["repos"] for hook in repo["hooks"]}

# Default checks that no commit can run, or that another hook already covers.
ELSEWHERE = {
    ("json", "syntax"): "the check-json hook reads every JSON file",
    ("pdf", "verify"): "needs a built PDF",
    ("pdf", "numbering"): "needs a built PDF",
    ("pdf", "table-spacing"): "needs a built PDF",
}


def _hooked() -> set[tuple[str, str]]:
    """Return the (group, scope) pairs that the commit hooks name; scope is "" for a whole group."""
    pairs = set()
    for hook in HOOKS.values():
        words = shlex.split(hook.get("entry", ""))
        if words[:2] != ["./binder/binder", "check"] or "manual" in hook.get("stages", []):
            continue
        scopes = [after for word, after in zip(words, words[1:]) if word == "--scope"]
        pairs |= {(words[2], scope) for scope in scopes or [""]}
    return pairs


def test_default_checks_outside_the_shared_hook_have_their_own():
    hooked = _hooked()
    missing = [
        f"{check.group} --scope {check.name}"
        for check in CHECKS
        if check.default
        and runner.SCOPE_SPECS[check.group, check.name].locality is runner.Locality.SPECIALIZED_HOOK
        and not {(check.group, ""), (check.group, check.name)} & hooked
        and (check.group, check.name) not in ELSEWHERE
    ]
    assert not missing, f"no commit hook runs: {missing}"


_TRIGGERS = sorted(
    {
        path
        for spec in runner.SCOPE_SPECS.values()
        if spec.locality is not runner.Locality.SPECIALIZED_HOOK
        for path in spec.escalate_on
        if path[0] != "<"
    }
    | {"books/config/binder/binder.yaml"}
)

_SPECIALIZED_TRIGGERS = sorted(
    {
        (spec.group, spec.scope, path)
        for spec in runner.SCOPE_SPECS.values()
        if spec.locality is runner.Locality.SPECIALIZED_HOOK
        for path in spec.escalate_on
        if path[0] != "<"
    }
)


@pytest.mark.parametrize("path", _TRIGGERS)
def test_shared_hook_starts_for_every_file_that_rechecks_the_book(path):
    assert (ROOT / path).exists(), f"{path} moved: update the check or _precommit_runner.py"
    changed = f"{path}example.py" if path.endswith("/") else path
    assert re.search(HOOKS["book-check-all"]["files"], changed)


@pytest.mark.parametrize("group, scope, path", _SPECIALIZED_TRIGGERS)
def test_specialized_hooks_start_for_their_own_escalation_files(group, scope, path):
    assert (ROOT / path).exists(), f"{path} moved: update the check or _precommit_runner.py"
    changed = f"{path}example.py" if path.endswith("/") else path
    matching_hooks = [
        hook
        for hook in HOOKS.values()
        if shlex.split(hook.get("entry", ""))[:3] == ["./binder/binder", "check", group]
        and "manual" not in hook.get("stages", [])
        and (
            "--scope" not in shlex.split(hook.get("entry", ""))
            or scope in shlex.split(hook.get("entry", ""))
        )
    ]
    assert any(re.search(hook.get("files", ""), changed) for hook in matching_hooks), (
        f"specialized hook(s) for {group}:{scope} do not trigger on {changed}"
    )


@pytest.mark.parametrize("name", ["books/vol1/images/a.svg", "books/vol4/01_a/images/svg/b.svg"])
def test_svg_figures_have_their_currency_checked(name):
    hook = HOOKS["book-check-svg-currency"]
    assert re.search(hook["files"], name)
    assert hook["entry"].endswith("check pre-commit --scope currency")


@pytest.mark.parametrize(
    "command, checks",
    [
        (["rm", "-q", "books/a.png"], True),
        (["mv", "books/a.png", "books/b.png"], True),
        (["rm", "-q", "notes.txt"], False),
    ],
)
def test_a_commit_that_only_deletes_rechecks_the_book(tmp_path, command, checks):
    """pre-commit itself starts no hook for a deleted file."""
    program = tmp_path / "binder" / "binder"
    program.parent.mkdir()
    program.write_text("#!/bin/sh\necho checked\n")
    program.chmod(0o755)
    (tmp_path / "books").mkdir()
    (tmp_path / "books" / "a.png").write_text("x")
    (tmp_path / "notes.txt").write_text("x")
    git = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com"]
    for words in (["init", "-q"], ["add", "."], ["commit", "-qm", "start"], command):
        subprocess.run([*git, *words], cwd=tmp_path, check=True)
    hook = HOOKS["book-check-deletions"]
    assert hook["always_run"] and not hook["pass_filenames"]
    run = subprocess.run(
        shlex.split(hook["entry"]), cwd=tmp_path, check=True, capture_output=True, text=True
    )
    assert run.stdout == ("checked\n" if checks else "")

    # GitHub checks the commits of a pull request, where nothing is staged.
    subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-qm", "delete"], cwd=tmp_path, check=True)
    refs = {"PRE_COMMIT_FROM_REF": "HEAD~1", "PRE_COMMIT_TO_REF": "HEAD"}
    run = subprocess.run(
        shlex.split(hook["entry"]), cwd=tmp_path, check=True, capture_output=True, text=True,
        env={**os.environ, **refs},
    )
    assert run.stdout == ("checked\n" if checks else "")
