"""Every check that runs by default also runs on the commits that can break it."""

import re
import shlex
from pathlib import Path

import pytest
import yaml

from binder.cli.commands import _precommit_runner as runner
from binder.topics.registry import CHECKS

ROOT = Path(__file__).resolve().parents[2]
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


_SOURCE = Path(runner.__file__).read_text(encoding="utf-8")
_NAMED_FILES = sorted(set(re.findall(r'"((?:binder|books)/[^"]+\.\w+)"', _SOURCE)))


@pytest.mark.parametrize("path", _NAMED_FILES)
def test_shared_hook_starts_for_every_file_the_runner_reacts_to(path):
    assert (ROOT / path).is_file(), f"{path} moved: update _precommit_runner.py"
    assert re.search(HOOKS["book-check-all"]["files"], path)
