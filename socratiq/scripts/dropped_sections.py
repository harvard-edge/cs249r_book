"""List chapter sections that a book release would remove or move.

Reading progress is saved by chapter path and section anchor, so a reader loses
the mark for a section that is renamed, demoted or moved to another chapter.

Usage: python3 socratiq/scripts/dropped_sections.py vol1=LIVE vol2=LIVE
LIVE is the commit each volume was published from. The new book is the last
commit on this branch, so commit a repair before checking again.
"""

import re
import subprocess
import sys

# The reader tracks only numbered level-two sections with a sec- anchor, and
# none in these folders (src_reader/progress/index.js).
UNTRACKED = ("frontmatter", "backmatter", "parts")
SECTION = re.compile(r"^(?P<path>[^:]+):##\s.*\{(?P<attributes>[^{}]*)\}\s*$")


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    # A mistyped tag or volume must stop the check, not report that nothing changed.
    if result.returncode:
        raise SystemExit(result.stderr.strip() or f"No sections found by git {' '.join(args)}")
    return result.stdout


def sections(revision, volume):
    # Personal Git settings can add line numbers or colors to this output.
    listing = git("grep", "--full-name", "--no-line-number", "--no-column", "--no-heading", "--no-color",
                  "-E", "^##[[:space:]].*[{].*#sec-", revision, "--", f":/books/{volume}/*.qmd",
                  *(f":(top,exclude)books/{volume}/{folder}/*" for folder in UNTRACKED))
    found = set()
    for line in listing.splitlines():
        match = SECTION.match(line.removeprefix(revision + ":"))
        attributes = match["attributes"].split() if match else []
        if {".unnumbered", ".unlisted", "-"}.isdisjoint(attributes):
            found |= {f"{match['path']}#{a[1:]}" for a in attributes if a.startswith("#sec-")}
    return found


def main(arguments):
    if not arguments or not all(re.fullmatch(r"vol\d+=.+", argument) for argument in arguments):
        raise SystemExit(__doc__)
    for argument in arguments:
        volume, live = argument.split("=", 1)
        old, new = sections(live, volume), sections("HEAD", volume)
        dropped = sorted(old - new)
        print(f"{volume}: {len(dropped)} of {len(old)} tracked sections in {live} are gone")
        for section in dropped:
            print("  " + section)


if __name__ == "__main__":
    main(sys.argv[1:])
