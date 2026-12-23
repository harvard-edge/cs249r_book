"""List chapter sections that a book release would remove or move.

Reading progress is saved by chapter path and section anchor, so a reader loses
the mark for a section that is renamed, demoted or moved to another chapter.

Usage: git fetch origin gh-pages:refs/remotes/origin/gh-pages
       python3 socratiq/scripts/dropped_sections.py vol1 vol2 vol3 vol4

This compares the published pages on origin/gh-pages with the last commit on
this branch, so commit a repair before checking again.
"""

import re
import subprocess
import sys

LIVE = "origin/gh-pages"
# The reader tracks only numbered level-two sections with a sec- anchor, and
# none in these folders (src_reader/progress/index.js).
UNTRACKED = {"frontmatter", "backmatter", "parts"}
HEADING = re.compile(r"##\s.*\{([^{}]*)\}\s*")
SECTION = re.compile(r'<section id="(sec-[^"]+)" class="([^"]*)"')


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    # A mistyped volume or a missing branch must stop the check, not report that nothing changed.
    if result.returncode:
        raise SystemExit(result.stderr.strip() or f"Nothing found by git {' '.join(args)}")
    return result.stdout


def grep(pattern, revision, pathspec):
    """Yield the chapter and text of each matching line."""
    # Personal Git settings can add line numbers or colors to this output.
    lines = git("grep", "--full-name", "--no-line-number", "--no-column", "--no-heading", "--no-color",
                "-E", pattern, revision, "--", f":/{pathspec}")
    for line in lines.splitlines():
        path, text = line.removeprefix(revision + ":").split(":", 1)
        path = path.removeprefix("books/").rsplit(".", 1)[0]
        if UNTRACKED.isdisjoint(path.split("/")):
            yield path, text


def live_sections(volume):
    return {f"{path}#{anchor}" for path, text in grep('<section id="sec-', LIVE, f"{volume}/*.html")
            for anchor, classes in SECTION.findall(text)
            if "level2" in classes.split() and {"unnumbered", "unlisted"}.isdisjoint(classes.split())}


def new_sections(volume):
    # Only the chapters in the website's list become pages.
    config = git("show", f"HEAD:books/config/_quarto-html-{volume}.yml")
    pages = set(re.findall(rf"^\s+- ({volume}/\S+)\.qmd\s*$", config, re.MULTILINE))
    found = set()
    for path, text in grep("^##[[:space:]].*[{].*#sec-", "HEAD", f"books/{volume}/*.qmd"):
        match = HEADING.fullmatch(text)
        attributes = match[1].split() if match else []
        if path in pages and {".unnumbered", ".unlisted", "-"}.isdisjoint(attributes):
            found |= {path + a for a in attributes if a.startswith("#sec-")}
    return found


def main(volumes):
    if not volumes or not all(re.fullmatch(r"vol\d+", volume) for volume in volumes):
        raise SystemExit(__doc__)
    for volume in volumes:
        old = live_sections(volume)
        if not old:
            raise SystemExit(f"No tracked sections in the published pages of {volume}")
        dropped = sorted(old - new_sections(volume))
        print(f"{volume}: {len(dropped)} of {len(old)} published sections are gone")
        for section in dropped:
            print("  " + section)


if __name__ == "__main__":
    main(sys.argv[1:])
