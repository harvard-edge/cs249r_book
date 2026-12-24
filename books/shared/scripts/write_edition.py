#!/usr/bin/env python3
"""Tell the PDF which version of the book it is.

Runs before each PDF render and writes shared/tex/_edition.tex, which
shared/tex/header-includes.tex reads. The version appears on the page behind
the title page and in the PDF's document properties.

The version comes from, in order:
  1. BOOK_VERSION_VOL1 / BOOK_VERSION_VOL2 (such as "vol1-v0.8.4"). The release
     workflow sets these, because it creates the tag only after the build.
  2. The volume's latest git tag: the version itself when that tag is the
     commit being built, otherwise "Preview build after version X".
  3. Neither (a volume not yet released): "Draft".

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


def label(vol: int, given: str) -> str:
    if given:
        m = VERSION.match(given)
        if not m:
            raise SystemExit(f"write_edition.py: {given!r} is not a version such as vol{vol}-v1.2.3")
        return f"Version {m.group(1)}"
    tag = latest_tag(vol)
    if not tag:
        return "Draft"
    number = VERSION.match(tag).group(1)
    if git("rev-parse", f"{tag}^{{commit}}") == git("rev-parse", "HEAD"):
        return f"Version {number}"
    return f"Preview build after version {number}"


def render(vol: int, version: str, day: date, commit: str, press: bool) -> str:
    head = "% Written by shared/scripts/write_edition.py before each PDF render. Do not edit."
    if press:
        page = f"vol{vol}/tex/mit-press.tex"
        if not (BOOKS / page).is_file():
            raise SystemExit(f"write_edition.py: Volume {vol} has no MIT Press edition (books/{page} is missing)")
        return f"{head}\n\\input{{{page}}}\n"
    built = f"{day:%B} {day.day}, {day.year}" + (f" (source {commit})" if commit else "")
    lines = [
        head,
        rf"\renewcommand{{\EditionVersion}}{{{version}}}",
        rf"\renewcommand{{\EditionBuilt}}{{{built}}}",
        rf"\renewcommand{{\EditionAddress}}{{mlsysbook.ai/vol{vol}}}",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    vol = volume((BOOKS / "_quarto.yml").read_text(encoding="utf-8"))
    version = label(vol, os.environ.get(f"BOOK_VERSION_VOL{vol}", "").strip())
    press = os.environ.get("BOOK_EDITION", "") == "press"
    OUT.write_text(render(vol, version, date.today(), git("rev-parse", "--short=10", "HEAD"), press),
                   encoding="utf-8")
    print(f"PDF edition: Volume {vol}, {'MIT Press edition' if press else version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
