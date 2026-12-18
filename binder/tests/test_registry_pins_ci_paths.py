"""Every pinned file must trigger the pin check, in CI and in the local hook.

Added 2026-12-18 (SSOT final audit, Codex S2-18): book validation ran the pin
check only on book paths, so a StaffML or TinyTorch edit, or a chapter CSV
input, could change a pinned number unchecked.
"""

from __future__ import annotations

import re
from fnmatch import fnmatch
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "book-registry-pins.yml"


def _pinned_files() -> set[str]:
    manifest = yaml.safe_load((ROOT / "binder" / "tools" / "audits" / "registry_pins.yaml").read_text())
    pins = manifest["pins"] if isinstance(manifest, dict) else manifest
    return {pin["file"] for pin in pins}


def _chapter_inputs() -> set[str]:
    """Chapter data files a pinned chapter's cells read (e.g. data/*.csv)."""
    inputs = set()
    for rel in _pinned_files():
        chapter_dir = (ROOT / rel).parent
        if rel.startswith("books/"):
            inputs.update(p.relative_to(ROOT).as_posix() for p in chapter_dir.glob("data/*.csv"))
    return inputs


def _workflow_globs() -> dict[str, list[str]]:
    on = yaml.safe_load(WORKFLOW.read_text())
    on = on.get("on", on.get(True))  # PyYAML reads the bare key `on` as True
    return {event: on[event]["paths"] for event in ("push", "pull_request")}


def _hook_pattern() -> re.Pattern[str]:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if hook["id"] == "book-check-registry-pins":
                return re.compile(hook["files"])
    raise AssertionError("book-check-registry-pins hook not found")


def _glob_matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-2])
    return fnmatch(path, pattern)


def test_every_pinned_file_and_input_triggers_the_ci_job():
    targets = _pinned_files() | _chapter_inputs()
    for event, globs in _workflow_globs().items():
        missing = sorted(t for t in targets if not any(_glob_matches(t, g) for g in globs))
        assert not missing, f"{event} paths miss pinned files: {missing[:5]}"


def test_every_pinned_file_and_input_triggers_the_local_hook():
    pattern = _hook_pattern()
    missing = sorted(t for t in _pinned_files() | _chapter_inputs() if not pattern.match(t))
    assert not missing, f"book-check-registry-pins misses: {missing[:5]}"
