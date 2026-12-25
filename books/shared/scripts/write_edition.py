#!/usr/bin/env python3
"""Tell the PDF and the EPUB which version of the book they are.

Runs before each PDF render and writes shared/tex/_edition.tex, which
shared/tex/header-includes.tex reads. The version appears on the page behind
the title page and in the PDF's document properties. epub_postprocess.py calls
label() and draft_notice() to put the same words on the EPUB's title page. The
website shows the version from the `doi:` line of the volume's index.qmd.

The version comes from, in order:
  1. BOOK_VERSION_VOL1 / BOOK_VERSION_VOL2 (such as "vol1-v0.8.4"). The release
     workflow sets these, because it creates the tag only after the build.
  2. The volume's latest git tag: the version itself when that tag is the
     commit being built, otherwise "Preview build after version X".
  3. Neither (a volume without a git release tag yet): the version on the `doi:`
     line of its index.qmd — "v0.1.0-draft" becoming "Draft 0.1.0, not yet
     released" (with DRAFT_NOTICE), or a clean "v0.1.0" becoming
     "Version 0.1.0 (Open Preview)" (without DRAFT_NOTICE).

PDFs built here are not the MIT Press edition and do not carry its name. For the
edition MIT Press publishes, set BOOK_EDITION=press: the volume's
tex/mit-press.tex then supplies the publisher and the copyright page.
"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import date
from pathlib import Path

BOOKS = Path(__file__).resolve().parents[2]
OUT = BOOKS / "shared" / "tex" / "_edition.tex"
VERSION = re.compile(r"^(?:vol\d-)?v?(\d+\.\d+\.\d+)$")
DRAFT_NUMBER = re.compile(r'^\s*doi:\s*"v?(\d+\.\d+\.\d+)-draft"', re.M)
INDEX_VERSION = re.compile(r'^\s*doi:\s*"v?(\d+\.\d+\.\d+)"', re.M)
DRAFT_NOTICE = ("This volume is still being written. It will change and may contain errors, "
                "so please wait for the release before teaching from it or citing it.")


def git(*args: str) -> str:
    try:
        run = subprocess.run(["git", "-C", str(BOOKS), *args], capture_output=True, text=True)
    except OSError:
        return ""
    return run.stdout.strip() if run.returncode == 0 else ""


def volume(config: str) -> int:
    m = re.search(r"^\s*output-dir:\s*\S*pdf-vol([1-4])", config, re.M)
    if not m:
        raise SystemExit("write_edition.py: _quarto.yml does not name a pdf-volN output-dir")
    return int(m.group(1))


def latest_tag(vol: int) -> str:
    tags = [t for t in git("tag", "-l", f"vol{vol}-v*").split() if VERSION.match(t)]
    return max(tags, key=lambda t: tuple(map(int, VERSION.match(t).group(1).split("."))), default="")


def draft_label(index: str) -> str:
    m = DRAFT_NUMBER.search(index)
    if m:
        return f"Draft {m.group(1)}, not yet released"
    m = INDEX_VERSION.search(index)
    if m:
        return f"Version {m.group(1)} (Open Preview)"
    return "Draft, not yet released"


def draft_notice(version: str) -> str:
    return DRAFT_NOTICE if version.startswith("Draft") else ""


def built_on(day: date, commit: str) -> str:
    return f"{day:%B} {day.day}, {day.year}" + (f" (source {commit})" if commit else "")


def commit() -> str:
    return git("rev-parse", "--short=10", "HEAD")


def label(vol: int, given: str) -> str:
    if given:
        m = VERSION.match(given)
        if not m:
            raise SystemExit(f"write_edition.py: {given!r} is not a version such as vol{vol}-v1.2.3")
        return f"Version {m.group(1)}"
    tag = latest_tag(vol)
    if not tag:
        return draft_label((BOOKS / f"vol{vol}" / "index.qmd").read_text(encoding="utf-8"))
    number = VERSION.match(tag).group(1)
    if git("rev-parse", f"{tag}^{{commit}}") == git("rev-parse", "HEAD"):
        return f"Version {number}"
    return f"Preview build after version {number}"


def requested(vol: int) -> str:
    """The volume's label, using the version the release workflow set, if any."""
    return label(vol, os.environ.get(f"BOOK_VERSION_VOL{vol}", "").strip())


def render(vol: int, version: str, day: date, source: str, press: bool) -> str:
    head = "% Written by shared/scripts/write_edition.py before each PDF render. Do not edit."
    if press:
        page = f"vol{vol}/tex/mit-press.tex"
        if not (BOOKS / page).is_file():
            raise SystemExit(f"write_edition.py: Volume {vol} has no MIT Press edition (books/{page} is missing)")
        return f"{head}\n\\input{{{page}}}\n"
    lines = [
        head,
        rf"\renewcommand{{\EditionVersion}}{{{version}}}",
        rf"\renewcommand{{\EditionBuilt}}{{{built_on(day, source)}}}",
        rf"\renewcommand{{\EditionAddress}}{{mlsysbook.ai/vol{vol}}}",
        rf"\renewcommand{{\EditionNotice}}{{{draft_notice(version)}}}",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    vol = volume((BOOKS / "_quarto.yml").read_text(encoding="utf-8"))
    version = requested(vol)
    press = os.environ.get("BOOK_EDITION", "") == "press"
    OUT.write_text(render(vol, version, date.today(), commit(), press),
                   encoding="utf-8")
    print(f"PDF edition: Volume {vol}, {'MIT Press edition' if press else version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
