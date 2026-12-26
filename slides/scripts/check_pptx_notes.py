#!/usr/bin/env python3
"""Fail if any PowerPoint slide has no speaker notes or no alternative text.

A notes pane that holds only the timing line ("2 min · Core") counts as empty.

The slides site says every PowerPoint file holds the speaker notes. Releases
through slides-v0.1.2 shipped without them and nothing noticed, so the dev
build and the publish workflow both run this check on their output.

Each slide is one picture, so its alternative text is all that a screen reader
can read. pdf2pptx.py writes it; the file name it would otherwise get
("slide-01.png") does not count.

The first slide is the exception: its presenter line is a text box, so an
instructor can type their name over "Your Name" without rebuilding the deck.
A released file without that box is a problem too.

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


def has_description(slide) -> bool:
    """True if the slide picture has alternative text."""
    texts = [s._element.nvPicPr.cNvPr.get("descr") or "" for s in slide.shapes if hasattr(s._element, "nvPicPr")]
    return bool(texts) and all(len(t.split()) >= 2 for t in texts)


def has_presenter_box(slide) -> bool:
    """True if the title slide's presenter line is a text box with words in it."""
    # 2026-12-26: the slides site tells instructors to type their name over the
    # placeholder in PowerPoint, so a file where it is part of the picture fails.
    return any(s.name == "Presenter" and s.has_text_frame and s.text_frame.text.strip() for s in slide.shapes)


def empty_slides(path: Path) -> tuple[list[int], list[int], int]:
    """Slides without notes, slides without alternative text, and the count."""
    slides = list(Presentation(str(path)).slides)
    empty = [i for i, s in enumerate(slides, 1) if not has_script(s)]
    bare = [i for i, s in enumerate(slides, 1) if not has_description(s)]
    return empty, bare, len(slides)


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
            empty, bare, total = empty_slides(path)
            checked += 1
            if empty or not total:
                print(f"  ❌ {path}: {len(empty)} of {total} slides have no notes {empty[:10]}")
                bad += 1
            if bare:
                print(f"  ❌ {path}: {len(bare)} of {total} slides have no alternative text {bare[:10]}")
                bad += 1
            if total and not has_presenter_box(Presentation(str(path)).slides[0]):
                print(f"  ❌ {path}: the title slide's presenter line is not an editable text box")
                bad += 1
    print(f"{'❌' if bad else '✅'} Checked speaker notes, alternative text, and the presenter line in {checked} PowerPoint files, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
