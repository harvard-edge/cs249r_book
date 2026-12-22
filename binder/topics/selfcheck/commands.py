"""Binder's commands answer as documented.

The check runs commands that change nothing, such as ``binder reset`` and ``binder check``, and
compares the exit code and the output with `CASES`. It finds help that no longer
lists a command, and removed commands that work again::

    ./binder/binder build reset pdf --vol1      removed: must fail and name the new command
    ./binder/binder reset pdf --vol1            the new command

If a command changes on purpose, change its case.
"""

from __future__ import annotations

import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from binder.topics.check import Check, Finding

_COLOR = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SECONDS = 20
_MAIN = "binder/cli/main.py"


@dataclass(frozen=True)
class Case:
    """A command, and the exit code and output that it must have."""

    name: str
    command: str
    exit_code: int
    shows: tuple[str, ...] = ()
    hides: tuple[str, ...] = ()


# A table's columns wrap and cut long text, so look for short words such as scope names.
CASES = (
    Case(
        "top-level help exposes canonical command families",
        "help",
        0,
        (
            "MLSysBook CLI",
            "build [fmt]",
            "check <group>",
            "release",
            "reset <fmt|all>",
            "[--vol1|--vol2|--vol3|--vol4]",
        ),
    ),
    Case("top-level --help prints Binder help banner", "--help", 0, ("MLSysBook CLI", "binder")),
    Case("top-level -h prints Binder help banner", "-h", 0, ("MLSysBook CLI", "binder")),
    Case(
        "build help does not advertise reset",
        "build --help",
        0,
        (
            "Usage: ./binder/binder build",
            "./binder/binder build pdf intro,training --vol1",
            "--no-cover",
            "--print-marks",
            "--parallel",
            "--each-chapter",
            "--keep-workspaces",
        ),
        hides=("build reset",),
    ),
    Case(
        "debug help documents worktree debugging",
        "debug --help",
        0,
        (
            "Usage: ./binder/binder debug",
            "--chapter",
            "--parallel",
            "./binder/binder debug pdf --vol1 --parallel 4",
        ),
    ),
    Case(
        "parallel build rejects flags it cannot pass through",
        "build pdf --vol1 --layout --parallel",
        1,
        ("--layout is not supported with --parallel",),
    ),
    Case(
        "bare reset is help-only",
        "reset",
        0,
        (
            "binder reset <html|pdf|epub|all> [--vol1|--vol2|--vol3|--vol4|--all]",
            "./binder/binder reset pdf --vol1",
        ),
    ),
    Case(
        "reset help documents explicit target shape",
        "reset help",
        0,
        ("reset pdf --vol1", "reset epub --vol2", "reset all"),
    ),
    Case(
        "reset rejects unknown target",
        "reset nope",
        1,
        ("invalid choice", "html", "pdf", "epub", "all"),
    ),
    Case(
        "build reset is a hard migration error",
        "build reset pdf --vol1",
        1,
        (
            "`binder build reset` was removed.",
            "./binder/binder reset <html|pdf|epub|all> [--vol1|--vol2|--vol3|--vol4]",
        ),
    ),
    Case(
        "top-level pdf command is removed",
        "pdf reset --vol1",
        1,
        (
            "Top-level 'pdf' commands were removed.",
            "Build with: ./binder/binder build pdf",
            "Reset YAML with: ./binder/binder reset pdf [--vol1|--vol2|--vol3|--vol4]",
        ),
    ),
    Case(
        "check catalogue includes CLI and math checks",
        "check",
        0,
        ("binder check <group>", "cli", "contract", "math", "multiplier-style"),
    ),
    Case(
        "check cli help lists its scopes",
        "check cli help",
        0,
        ("binder check cli", "contract", "binder-canonical"),
    ),
    Case(
        "check math help shows multiplier prose scope",
        "check math help",
        0,
        (
            "binder check math",
            "prose-contract",
            "multiplier-style",
            "body-prose",
            "multiplier suffixes",
        ),
    ),
    Case(
        "format help remains routed through command namespace",
        "format help",
        0,
        ("binder format", "python", "prettify"),
    ),
    Case(
        "bib help remains routed through command namespace",
        "bib help",
        0,
        ("binder bib", "mechanical", "normalize", "sync"),
    ),
    Case(
        "bib mechanical accepts pre-commit option before filenames",
        "bib mechanical --dry-run --pre-commit CITATION.bib",
        0,
        ("CITATION.bib", "Done:"),
    ),
    Case("clean help documents artifact cleanup", "clean help", 0, ("binder clean", "artifacts")),
    Case(
        "release help documents the release gate",
        "release --help",
        0,
        ("binder release", "--dry-run", "--json", "--include-network", "--skip-build"),
    ),
    Case(
        "release dry-run emits structured stage plan",
        "release --dry-run --json",
        0,
        (
            '"schema_version": "binder-release/v1"',
            '"status": "planned"',
            '"stages"',
            '"labels-vol1"',
            '"labels-vol4"',
            '"build-vol1-pdf"',
            '"build-vol4-pdf"',
            '"pdf-vol2-verify"',
            '"pdf-vol4-verify"',
            '"final-check-all"',
        ),
    ),
    Case(
        "bare layout prints help and exits zero", "layout", 0, ("binder layout", "--vol3", "--vol4")
    ),
    Case("list rejects unknown flag", "list --bogus", 1, ("Usage: ./binder/binder list",)),
    Case(
        "info help exposes 4-volume selectors", "info --help", 0, ("--vol3", "--vol4", "--volume")
    ),
    Case(
        "headings help exposes 4-volume selectors",
        "headings --help",
        0,
        ("--vol3", "--vol4", "--volume"),
    ),
    Case(
        "audit chapter-pdf help exits zero and lists 4 volumes",
        "audit chapter-pdf --help",
        0,
        ("--vol3", "--vol4"),
    ),
)


def _run(root: Path, case: Case) -> list[Finding]:
    """Run one command and return what is wrong with its answer."""
    label = f"./binder/binder {case.command}"
    try:
        done = subprocess.run(
            [str(root / "binder" / "binder"), *case.command.split()],
            cwd=root,
            env=os.environ | {"NO_COLOR": "1", "PYTHONUNBUFFERED": "1", "TERM": "dumb"},
            capture_output=True,
            text=True,
            timeout=_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return [
            Finding(
                1,
                "cli_contract_timeout",
                f"{label} timed out after {_SECONDS}s.",
                suggestion="Help and error messages must not start a build.",
            )
        ]
    output = _COLOR.sub("", done.stdout + done.stderr)
    context = "\n".join(line.rstrip() for line in output.splitlines() if line.strip())[:1400]
    found = []
    if done.returncode != case.exit_code:
        found.append(
            Finding(
                1,
                "cli_contract_exit",
                f"{label} returned {done.returncode}; expected {case.exit_code} ({case.name}).",
                context,
                "Help returns 0. Removed commands and wrong arguments return 1.",
            )
        )
    missing = [text for text in case.shows if text not in output]
    if missing:
        found.append(
            Finding(
                1,
                "cli_contract_missing_output",
                f"{label} is missing expected output for: {', '.join(missing)}.",
                context,
                "Restore the text, or change the case in binder/topics/selfcheck/commands.py "
                "if the command changed on purpose.",
            )
        )
    unexpected = [text for text in case.hides if text in output]
    if unexpected:
        found.append(
            Finding(
                1,
                "cli_contract_unexpected_output",
                f"{label} still prints retired text: {', '.join(unexpected)}.",
                context,
                "Remove the old text from the help.",
            )
        )
    return found


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report the commands that do not answer as documented."""
    if not (root / "binder" / "binder").exists():
        message = "Binder entry point does not exist."
        yield "binder/binder", Finding(1, "cli_contract_missing_entrypoint", message)
        return
    with ThreadPoolExecutor(max_workers=8) as pool:
        for found in pool.map(lambda case: _run(root, case), CASES):
            yield from ((_MAIN, finding) for finding in found)


CHECK = Check(
    group="cli",
    name="contract",
    report_name="cli-contract",
    description="Public Binder CLI command contract",
    find_in_repo=find_in_repo,
    note="public Binder command contract",
)
