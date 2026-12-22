"""Every input of the pin check must trigger it, in CI and in the local hook.

Added 2026-12-18 (SSOT final audit, Codex S2-18): book validation ran the pin
check only on book paths, so a StaffML or TinyTorch edit, or a chapter CSV
input, could change a pinned number unchecked.

Tightened 2026-12-18 (Codex re-audit N13): globs are matched with GitHub's
semantics (``*`` stays inside one path segment, ``**`` crosses them), the
targets include each pin's ``chapter`` and the registry and checker sources,
and negative controls prove that losing a path family fails the test.
Patterns apply in order with '!' exclusions, as GitHub does (second re-audit F6).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "book-registry-pins.yml"
CHECKER = "binder/tools/audit/registry_pins.py"
sys.path.insert(0, str(ROOT / "binder" / "tools" / "audit"))
import registry_pins as rp  # noqa: E402

# Pins live beside the content they check, in <unit>_pins.yml files (2026-12-18).


def _pins() -> list[dict]:
    return rp.load_pins()


def _targets() -> set[str]:
    """Every path whose change can alter a pinned number or its text."""
    targets = {CHECKER} | {p.relative_to(ROOT).as_posix() for p in rp.pin_files()}
    for pin in _pins():
        targets.add(pin["file"])
        if pin.get("chapter"):
            targets.add(pin["chapter"])
    for rel in list(targets):
        if rel.startswith("books/"):
            chapter_dir = (ROOT / rel).parent
            targets.update(p.relative_to(ROOT).as_posix() for p in chapter_dir.glob("data/*.csv"))
    # Pin expressions read the registry: every tracked registry source counts.
    tracked = subprocess.run(
        ["git", "ls-files", "mlsysim/mlsysim"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    targets.update(p for p in tracked if p.endswith((".py", ".yaml")))
    return targets


def _github_glob(pattern: str) -> re.Pattern[str]:
    """Compile a GitHub Actions path filter: ``**`` crosses '/', ``*`` and ``?`` do not."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def _workflow_globs(text: str) -> dict[str, list[str]]:
    on = yaml.safe_load(text)
    on = on.get("on", on.get(True))  # PyYAML reads the bare key `on` as True
    return {event: on[event]["paths"] for event in ("push", "pull_request")}


def _triggers(path: str, globs: list[str]) -> bool:
    """GitHub path filtering: patterns apply in order, and a later '!pattern' excludes."""
    included = False
    for glob in globs:
        negated = glob.startswith("!")
        if _github_glob(glob[1:] if negated else glob).match(path):
            included = not negated
    return included


def _uncovered_by_workflow(text: str) -> dict[str, list[str]]:
    targets = _targets()
    return {
        event: sorted(t for t in targets if not _triggers(t, globs))
        for event, globs in _workflow_globs(text).items()
    }


def _hook_pattern() -> re.Pattern[str]:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if hook["id"] == "book-check-registry-pins":
                return re.compile(hook["files"])
    raise AssertionError("book-check-registry-pins hook not found")


def test_every_pin_input_triggers_the_ci_job():
    for event, missing in _uncovered_by_workflow(WORKFLOW.read_text()).items():
        assert not missing, f"{event} paths miss pin inputs: {missing[:5]}"


def test_every_pin_input_triggers_the_local_hook():
    pattern = _hook_pattern()
    missing = sorted(t for t in _targets() if not pattern.match(t))
    assert not missing, f"book-check-registry-pins misses: {missing[:5]}"


@pytest.mark.parametrize(
    "old, new",
    [
        ("'books/**'", "'books/*'"),  # one segment only: chapters fall out
        ("'mlsysim/mlsysim/**'", "'not-covered/**'"),
        ("'tinytorch/src/**'", "'tinytorch/src/*.md'"),
        ("'binder/tools/audit/registry_pins.py'", "'binder/tools/audit/other.py'"),
        # A later exclusion removes paths an earlier glob included (Codex second re-audit F6).
        ("'books/**'", "'books/**'\n      - '!books/vol2/**'"),
    ],
)
def test_losing_a_path_family_is_caught(old, new):
    text = WORKFLOW.read_text()
    assert text.count(old) == 2, old  # once under push, once under pull_request
    missing = _uncovered_by_workflow(text.replace(old, new))
    assert all(missing.values()), f"dropping {old} went unnoticed"


def test_github_glob_semantics():
    assert _github_glob("books/**").match("books/vol1/a/b.qmd")
    assert not _github_glob("books/*").match("books/vol1/a.qmd")
    assert _github_glob("books/*").match("books/index.qmd")
    assert _triggers("books/vol1/a.qmd", ["books/**", "!books/vol2/**"])
    assert not _triggers("books/vol2/a.qmd", ["books/**", "!books/vol2/**"])
    assert _triggers("books/vol2/a.qmd", ["books/**", "!books/vol2/**", "books/vol2/a.qmd"])
