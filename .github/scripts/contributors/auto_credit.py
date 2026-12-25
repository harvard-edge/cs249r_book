#!/usr/bin/env python3
"""Detect project(s) from a merged PR's changed-file paths.

Purpose:
    Deterministically map PR changed-file paths (top-level ``dir`` and
    ``extra_dirs`` from ``projects.json``) to canonical project keys; type
    detection is left to the workflow LLM step because PR titles alone are
    not reliable. Multi-project results are still high confidence because
    ``all-contributors-add.yml`` handles comma-separated projects natively.

Called by:
    - .github/workflows/all-contributors-auto-credit.yml

Inputs / Env:
    - ``argv[1]`` (optional): path to JSON file ``{"files": [...]}`` (reads
      stdin if omitted)

Outputs / Exit codes:
    - Writes ``{"projects": [...], "confidence": "high" | "low"}`` to stdout
    - 0: Completed cleanly
    - Non-zero: Invalid input JSON or unreadable file path
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Reuse the single source of truth for projects
sys.path.insert(0, str(Path(__file__).resolve().parent))
from projects import projects as _projects_list  # noqa: E402


def _project_dir_to_key() -> dict[str, str]:
    """Map every project's on-disk dir (and extra_dirs) to its canonical key."""
    out: dict[str, str] = {}
    for p in _projects_list():
        out[p["dir"]] = p["key"]
        for extra in p.get("extra_dirs", []):
            out[extra] = p["key"]
    return out


def detect_projects(files: list[str]) -> list[str]:
    """Return list of project keys touched by the PR's changed files.

    Order is the order projects were first encountered in the file list,
    so the most-changed area tends to come first.
    """
    dir_to_key = _project_dir_to_key()
    found: list[str] = []
    seen: set[str] = set()
    for f in files:
        for p_dir, key in dir_to_key.items():
            if f == p_dir or f.startswith(f"{p_dir}/"):
                if key not in seen:
                    found.append(key)
                    seen.add(key)
                break
    return found


def main() -> None:
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            data = json.load(f)
    else:
        data = json.load(sys.stdin)

    files = data.get("files", [])
    projects_found = detect_projects(files)

    json.dump({
        "projects": projects_found,
        "confidence": "high" if projects_found else "low",
    }, sys.stdout)


if __name__ == "__main__":
    main()
