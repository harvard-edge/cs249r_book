#!/usr/bin/env python3
"""Which changes are book inputs, and what book-validate-dev builds for them.

One authority for decisions that must agree:

* which pushes trigger book-validate-dev (`trigger_patterns`, mirrored in the
  workflow's `on.*.paths` and held there by test_book_scope.py);
* what a run builds (`build-target`); and
* whether a finished run may still publish its badges (`is_still_current`).

A push that changes any book input builds all four volumes. Per-volume
selection is not sound for pushes: each volume's HTML embeds the series-wide
concept graph, built from every volume's chapters and *_concepts.yml, and
vol2 loads vol1 data files, so a change inside one volume folder can alter
another volume. Pull requests still build only the volume a change sits in,
as a quick render gate; the push after merge is the full check.

2026-12-18: written after audits found that selective push builds left the
other volumes' badges stale, and that the old trigger list missed bibs/,
shared/config, slides/ and the notation macro builder.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Iterable

_VOLUME_DIR = re.compile(r"^(?:books|studysheets)/(vol[1-4])/")

# Paths no volume renders from. Everything else is a book input, so a new or
# unknown path counts as one. Entries ending in "/" are trees; the rest are
# single files. (Checked 2026-12-18: the Quarto configs run
# ../binder/tools/notation/build_notation.py and ../slides/tools/lectures.py, whose manifest of
# slides/ decks every volume embeds, and read mlsysim/, shared/ and bibs/.)
NON_BOOK = (
    "staffml/", "tinytorch/", "kits/", "labs/", "instructors/", "mlperf-edu/",
    "socratiq/", "courses/", "site/", "mlsysim/docs/", "mlsysim/vscode-ext/",
    "binder/vscode-ext/", "binder/postBuild", "binder/requirements.txt",
    ".github/", "docs/",
    "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "SECURITY.md", "CITATION.cff",
)
# Book inputs inside the trees above (prefixes): the workflows that build the
# book and their scripts (book-registry-pins and book-reviewed-figure-assets
# are small checks that test themselves), this module and the badge publisher, and the TinyTorch requirements
# the validation job installs for repository-wide pre-commit.
BOOK_EXCEPTIONS = (
    ".github/workflows/book-validate-dev.yml", ".github/workflows/book-build-container.yml",
    ".github/workflows/book-preview-dev.yml", ".github/workflows/book-publish-live.yml",
    ".github/scripts/", "tinytorch/requirements.txt",
    "site/scripts/book_scope.py", "site/scripts/test_book_scope.py",
    "site/scripts/update_volume_status.py", "site/scripts/test_volume_status.py",
)
# Subtrees under BOOK_EXCEPTIONS that remain non-book inputs (for example,
# contributor table generators under .github/scripts/contributors/).
NON_BOOK_SUBTREES = (".github/scripts/contributors/",)
# File names that are never book inputs, in any folder. The contributors bot
# rewrites READMEs and .all-contributorsrc in [skip ci] commits; counting them
# would make a finished run's badges look stale with no new run coming.
# (Checked 2026-12-18: no render reads a README; taxonomy only checks that
# taxonomy/README.md exists.)
NON_BOOK_NAMES = ("README.md", ".all-contributorsrc")


def is_book_input(path: str) -> bool:
    if path.rsplit("/", 1)[-1] in NON_BOOK_NAMES:
        return False
    if path.startswith(NON_BOOK_SUBTREES):
        return False
    if path.startswith(BOOK_EXCEPTIONS):
        return True
    return not any(path.startswith(e) if e.endswith("/") else path == e for e in NON_BOOK)


def touches_book(paths: Iterable[str]) -> bool:
    return any(is_book_input(p) for p in paths)


def pull_request_target(paths: Iterable[str]) -> str:
    """The quick PR build: the one volume a change is confined to, else "all"."""
    volumes = set()
    for path in filter(is_book_input, paths):
        match = _VOLUME_DIR.match(path)
        if not match:
            return "all"
        volumes.add(match.group(1))
    return volumes.pop() if len(volumes) == 1 else "all"


def trigger_patterns() -> list[str]:
    """The workflow `paths` filter equivalent to is_book_input()."""
    glob = lambda p: p + "**" if p.endswith("/") else p  # noqa: E731
    # GitHub applies the patterns in order and the last match wins, so the
    # name exclusions come after the re-included exceptions.
    return (["**"] + ["!" + glob(p) for p in NON_BOOK] + [p + "**" for p in BOOK_EXCEPTIONS]
            + ["!" + glob(p) for p in NON_BOOK_SUBTREES]
            + ["!**/" + name for name in NON_BOOK_NAMES])


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, check=False)


def changed_paths(base: str, head: str = "HEAD") -> list[str] | None:
    """Every path changed between two commits, or None if git cannot say.

    Renames are split into delete + add so the old location counts too, and
    paths are NUL-separated so unusual names cannot dodge the prefix tests.
    Both ends are fetched first because CI checkouts are shallow.
    """
    if not base or set(base) == {"0"}:
        return None
    for ref in (base, head):
        if ref != "HEAD":
            _git("fetch", "--no-tags", "--depth=1", "origin", ref)
    result = _git("diff", "--no-renames", "--name-only", "-z", base, head)
    if result.returncode != 0:
        return None
    return [p for p in result.stdout.decode("utf-8", "replace").split("\0") if p]


def is_still_current(sha: str, branch: str,
                     diff: Callable[[str, str], list[str] | None] = changed_paths,
                     attempts: int = 3) -> bool | None:
    """Whether `sha` still describes the book on `branch` at origin.

    True if the branch tip is `sha` or only non-book files changed since (a
    bot commit such as the contributors list must not block publishing);
    False if book inputs moved on, so a re-run of an old run must not
    publish over newer results; None if git could not tell.
    """
    for _ in range(attempts):
        listed = _git("ls-remote", "origin", f"refs/heads/{branch}")
        tip = listed.stdout.decode().split() if listed.returncode == 0 else []
        if tip:
            break
    else:
        return None
    if tip[0] == sha:
        return True
    paths = diff(sha, tip[0])
    return None if paths is None else not touches_book(paths)


def build_target(event: str, base: str = "",
                 diff: Callable[[str], list[str] | None] = changed_paths) -> str:
    """What book-validate-dev builds for an automatic run of `event`."""
    if event != "pull_request":
        return "all"
    paths = diff(base) if base else None
    return "all" if paths is None else pull_request_target(paths)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-target", help="print the build target of an automatic run")
    build.add_argument("--event", required=True, help="github.event_name")
    build.add_argument("--base", default="", help="a pull request's base commit")
    args = parser.parse_args(argv)
    print(build_target(args.event, args.base))
    return 0


if __name__ == "__main__":
    sys.exit(main())
