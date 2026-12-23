#!/usr/bin/env python3
"""Fail if any PowerPoint slide has no speaker notes.

A notes pane that holds only the timing line ("2 min · Core") counts as empty.

The slides site says every PowerPoint file holds the speaker notes. Releases
through slides-v0.1.2 shipped without them and nothing noticed, so the dev
build and the publish workflow both run this check on their output.

Usage: python3 scripts/check_pptx_notes.py _build/vol1 _build/vol2
"""

import re
import sys
from pathlib import Path

from pptx import Presentation


TIMING = re.compile(r"^\s*\[?\d+(?:\.\d+)?\s*min\]?.*?(?:\n|$)")


def has_script(slide) -> bool:
    """True if the notes say something beyond the timing line."""
    if not slide.has_notes_slide:
        return False
    text = TIMING.sub("", slide.notes_slide.notes_text_frame.text, count=1)
    return len(text.split()) >= 5


def empty_slides(path: Path) -> tuple[list[int], int]:
    """Numbers of the slides without notes, and the number of slides."""
    slides = list(Presentation(str(path)).slides)
    empty = [i for i, s in enumerate(slides, 1) if not has_script(s)]
    return empty, len(slides)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    checked, bad = 0, 0
    for folder in sys.argv[1:]:
        files = sorted(Path(folder).glob("*.pptx"))
        if not files:
            print(f"  ❌ {folder}: no PowerPoint files")
            bad += 1
        for path in files:
            empty, total = empty_slides(path)
            checked += 1
            if empty or not total:
                print(f"  ❌ {path}: {len(empty)} of {total} slides have no notes {empty[:10]}")
                bad += 1
    print(f"{'❌' if bad else '✅'} Checked speaker notes in {checked} PowerPoint files, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
