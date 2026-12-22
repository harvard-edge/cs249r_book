"""List chapter sections that a book release would remove or move.

Reading progress is saved by chapter path and section anchor, so a reader loses
the mark for a section that is renamed, demoted or moved to another chapter.

Usage: python3 socratiq/scripts/dropped_sections.py vol1=vol1-v0.8.3 vol2=vol2-v0.3.3
Each argument names a volume and the tag or commit that is live now.
"""

import re
import subprocess
import sys

# The reader tracks only numbered level-two sections with a sec- anchor.
SECTION = re.compile(r"^(?P<path>[^:]+):##\s.*\{(?P<attributes>[^{}]*)\}\s*$")


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    # A mistyped tag or volume must stop the check, not report that nothing changed.
    if result.returncode:
        raise SystemExit(result.stderr.strip() or f"No sections found by git {' '.join(args)}")
    return result.stdout


def sections(revision, volume):
    listing = git("grep", "--full-name", "-E", "^##[[:space:]].*[{].*#sec-", revision, "--", f":/books/{volume}/[0-9]*/*.qmd")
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
