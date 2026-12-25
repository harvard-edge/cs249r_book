"""Single source of truth helpers for contribution projects.

Purpose:
    Load ``.github/scripts/contributors/projects.json`` and expose both a
    small Python API (``projects()``, ``keys()``, ``dirs()``, ...) and a CLI
    for workflows so adding, renaming, or reordering a project only edits
    ``projects.json``.

Called by:
    - .github/workflows/all-contributors-add.yml (CLI)
    - .github/workflows/all-contributors-auto-credit.yml (Python import via auto_credit.py)
    - .github/workflows/update-contributors.yml (CLI)
    - Sibling contributor scripts (``add_contributor.py``, ``auto_credit.py``,
      ``generate_main_readme.py``, ``generate_readme_tables.py``)

Inputs / Env:
    - Positional CLI subcommand: ``keys`` | ``aliases`` | ``dirs-overrides`` |
      ``extra-dirs`` | ``update-files`` | ``active-update-files`` | ``json``
    - Reads ``.github/scripts/contributors/projects.json`` and checks Git
      tracking via ``git ls-files`` for ``active-update-files``

Outputs / Exit codes:
    - Prints comma-separated strings, newline-separated paths, or JSON to stdout
    - 0: Valid subcommand executed
    - 2: Missing or unknown CLI subcommand

CLI commands (used from workflows that don't import Python directly):

    python3 projects.py keys             # PROJECTS env value
    python3 projects.py aliases          # PROJECT_ALIASES env value
    python3 projects.py dirs-overrides   # PROJECT_DIRS env value
    python3 projects.py extra-dirs       # PROJECT_EXTRA_DIRS env value
    python3 projects.py update-files     # configured generated files
    python3 projects.py active-update-files
    python3 projects.py json             # pretty-printed config dump
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "projects.json"
REPO_ROOT = CONFIG_PATH.parents[3]


def _config() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def projects() -> list[dict]:
    """Return the ordered list of project entries from ``projects.json``."""
    return _config()["projects"]


def extra_files() -> dict:
    """Return the ``extra_files`` block (root README, root config, etc.)."""
    return _config().get("extra_files", {})


def keys() -> list[str]:
    """Canonical project keys, in render order."""
    return [p["key"] for p in projects()]


def dirs() -> dict[str, str]:
    """Map project key → on-disk directory."""
    return {p["key"]: p["dir"] for p in projects()}


def alias_pairs() -> list[tuple[str, str]]:
    """List of (alias, canonical_key) tuples."""
    out: list[tuple[str, str]] = []
    for p in projects():
        for a in p.get("aliases", []):
            out.append((a, p["key"]))
    return out


def dir_overrides() -> list[tuple[str, str]]:
    """(project_key, dir) pairs only where they differ.

    Used by workflow env to keep PROJECT_DIRS minimal — projects whose key
    already equals their dir are implicit and need no override.
    """
    return [(p["key"], p["dir"]) for p in projects() if p["key"] != p["dir"]]


def extra_dir_pairs() -> list[tuple[str, str]]:
    """List of (extra_top_dir, canonical_key) tuples for multi-dir projects."""
    out: list[tuple[str, str]] = []
    for p in projects():
        for d in p.get("extra_dirs", []):
            out.append((d, p["key"]))
    return out


def env_projects() -> str:
    return ",".join(keys())


def env_aliases() -> str:
    return ",".join(f"{a}:{k}" for a, k in alias_pairs())


def env_dirs_overrides() -> str:
    return ",".join(f"{k}:{d}" for k, d in dir_overrides())


def env_extra_dirs() -> str:
    return ",".join(f"{d}:{k}" for d, k in extra_dir_pairs())


def update_files() -> list[str]:
    """All file paths the update-contributors workflow should stage and check."""
    extra = extra_files()
    out: list[str] = []
    if "root_config" in extra:
        out.append(extra["root_config"])
    if "root_readme" in extra:
        out.append(extra["root_readme"])
    if "site_contributors_json" in extra:
        out.append(extra["site_contributors_json"])
    for p in projects():
        out.append(f"{p['dir']}/.all-contributorsrc")
        out.append(f"{p['dir']}/README.md")
    return out


def _is_tracked(path: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--error-unmatch", path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def active_update_files() -> list[str]:
    """Generated contributor files present in the current branch checkout."""
    return [
        path
        for path in update_files()
        if (REPO_ROOT / path).exists() or _is_tracked(path)
    ]


_COMMANDS = {
    "keys": lambda: print(env_projects()),
    "aliases": lambda: print(env_aliases()),
    "dirs-overrides": lambda: print(env_dirs_overrides()),
    "extra-dirs": lambda: print(env_extra_dirs()),
    "update-files": lambda: print("\n".join(update_files())),
    "active-update-files": lambda: print("\n".join(active_update_files())),
    "json": lambda: print(json.dumps(_config(), indent=2)),
}


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in _COMMANDS:
        cmds = "|".join(_COMMANDS)
        print(f"usage: projects.py <{cmds}>", file=sys.stderr)
        return 2
    _COMMANDS[argv[1]]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
