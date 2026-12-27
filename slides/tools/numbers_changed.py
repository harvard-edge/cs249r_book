#!/usr/bin/env python3
"""List the slide numbers that changed since an earlier release.

Each deck's <name>_pins.yml records the numbers it takes from MLSysIM and the
calculation behind each one. This script compares those records at an earlier
tag or commit with the ones in the working tree and prints what changed, for
the release notes. It also names any deck whose "Numbers: MLSysIM X.Y.Z" line
does not give the current MLSysIM version.

Usage (from the repository root):
    python3 slides/tools/numbers_changed.py slides-v0.2.0

It changes nothing. To check that the slides match MLSysIM today, run
./binder/binder check registry --scope pins
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
VERSION = re.compile(r'^version\s*=\s*"([^"]+)"', re.M)
STAMP = re.compile(r"Numbers: MLSysIM (\d+\.\d+\.\d+)")


def git(*args):
    """Output of a git command, or exit with git's own message."""
    run = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if run.returncode:
        sys.exit(run.stderr.strip())
    return run.stdout


def pins(text):
    """The pins of one file by id."""
    return {p["id"]: p for p in (yaml.safe_load(text) or {}).get("pins") or []}


def old_pins(ref):
    """Every slide pin at ``ref``, by id."""
    names = git("ls-tree", "-r", "--name-only", ref, "--", "slides").split()
    found = {}
    for name in names:
        if re.fullmatch(r"slides/vol\d/[^/]+/[^/]+_pins\.yml", name):
            found.update(pins(git("show", f"{ref}:{name}")))
    return found


def new_pins():
    """Every slide pin in the working tree, by id."""
    found = {}
    for path in sorted(ROOT.glob("slides/vol*/*/*_pins.yml")):
        found.update(pins(path.read_text(encoding="utf-8")))
    return found


def main():
    """Print the changed numbers, then any deck with an out-of-date version line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("since", help="tag or commit of the earlier release")
    since = ap.parse_args().since
    before, now = old_pins(since), new_pins()
    was = VERSION.search(git("show", f"{since}:mlsysim/pyproject.toml")).group(1)
    current = VERSION.search((ROOT / "mlsysim/pyproject.toml").read_text(encoding="utf-8")).group(1)

    changed = [(before[i], now[i]) for i in now if i in before and before[i]["value"] != now[i]["value"]]
    print(f"MLSysIM {was} -> {current}: {len(changed)} slide number(s) changed")
    for old, new in changed:
        print(f"  {new['file']}: {old['value']} -> {new['value']}   in \"{new['quote']}\"")
    print(f"{len(now.keys() - before.keys())} number(s) newly recorded, {len(before.keys() - now.keys())} no longer recorded")

    for deck in sorted(ROOT.glob("slides/vol*/*/*.tex")):
        stamp = STAMP.search(deck.read_text(encoding="utf-8"))
        if stamp and stamp.group(1) != current:
            print(f"  {deck.relative_to(ROOT)}: says MLSysIM {stamp.group(1)}, now {current}")


if __name__ == "__main__":
    main()
