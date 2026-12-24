#!/usr/bin/env python3
"""Write the volume map pages of the Instructor Hub from the book sources.

One page per volume, instructors/volN-map.qmd. The text above the markers
    <!-- map:start -->  and  <!-- map:end -->
is edited by hand. The list between them is generated: every chapter in book
order under its part, with its title, its subtitle, the question that opens its
Purpose section, and links to the reading, the slides, and the study sheet.

The titles, subtitles, and questions come from the chapter files. The parts, the
order, and the links come from slides/tools/lectures.py, which the slides site
and the book already use, so the three sites cannot disagree.

Usage: python3 instructors/tools/volume_maps.py           write the pages
       python3 instructors/tools/volume_maps.py --check   fail if a page is stale
"""

import argparse
import html
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HUB = ROOT / "instructors"

spec = importlib.util.spec_from_file_location("lectures", ROOT / "slides" / "tools" / "lectures.py")
lectures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lectures)


def plain(text: str) -> str:
    """One line of Markdown as HTML: emphasis is kept, other markup is dropped."""
    text = " ".join(text.split())
    text = re.sub(r"\\index\{[^}]*\}", "", text)
    text = html.escape(text.replace("'", "\u2019"), quote=False)
    return re.sub(r"(?<!\w)[*_](.+?)[*_](?!\w)", r"<em>\1</em>", text)


def chapter_text(vol: str, chapter: str) -> dict:
    """The title, subtitle, and Purpose question of one chapter file."""
    path = ROOT / "books" / vol / chapter / f"{chapter}.qmd"
    text = path.read_text(encoding="utf-8")
    found = {
        "title": re.search(r"(?m)^# (.+?) \{#sec-[^}]*\}\s*$", text),
        "subtitle": re.search(r"(?ms)^::: \{\.chapter-subtitle\}\n(.+?)\n:::", text),
        "question": re.search(r"(?ms)^## Purpose \{.*?^([_*])(.+?\?)\1\s*$", text),
    }
    missing = [name for name, match in found.items() if not match]
    if missing:
        sys.exit(f"volume_maps.py: {path.relative_to(ROOT)} has no {' or '.join(missing)}")
    return {"title": plain(found["title"][1]), "subtitle": plain(found["subtitle"][1]),
            "question": plain(found["question"][2])}


def links(chapter: dict) -> str:
    def link(url, text):
        return f'<a href="{html.escape(url)}">{text}</a>'

    out = [link(chapter["book_url"], "Chapter")]
    decks = chapter["lectures"]
    if len(decks) > 1:
        parts = ", ".join(link(deck["slides_url"], deck["label"]) for deck in decks)
        out.append(f"Slides ({parts})")
    else:
        out.append(link(chapter["slides_url"], "Slides"))
    if chapter["sheet_url"]:
        draft = " (draft)" if "/studysheets-dev/" in chapter["sheet_url"] else ""
        out.append(link(chapter["sheet_url"], f"Study sheet{draft}"))
    return " · ".join(out)


def volume_block(vol: str, chapters: list) -> str:
    parts = lectures.book_parts(vol)
    lines, current = [], None
    for chapter in chapters:
        name = chapter["chapter"]
        if not name:  # Lecture 0, the course overview, has no chapter.
            continue
        part = parts.get(name, "")
        if part != current:
            lines.append(f'  <h2 class="part-head">{html.escape(part)}</h2>')
            current = part
        text = chapter_text(vol, name)
        lines += [f'  <div class="ch" id="ch-{chapter["num"]:02d}">',
                  f'    <div class="ch-num">{chapter["num"]}</div>',
                  '    <div class="ch-body">',
                  f'      <div class="ch-title">{text["title"]}</div>',
                  f'      <div class="ch-sub">{text["subtitle"]}</div>',
                  f'      <p class="ch-question">{text["question"]}</p>',
                  f'      <div class="ch-links">{links(chapter)}</div>',
                  "    </div>", "  </div>"]
    return "\n".join(["<!-- map:start -->", "```{=html}", '<div class="volume-map">',
                      *lines, "</div>", "```", "<!-- map:end -->"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if a page is out of date")
    args = parser.parse_args()
    stale = []
    for vol, chapters in lectures.volumes().items():
        page = HUB / f"{vol}-map.qmd"
        text = page.read_text(encoding="utf-8")
        block = volume_block(vol, chapters)
        new, count = re.subn(r"<!-- map:start -->.*?<!-- map:end -->", lambda _: block, text, flags=re.S)
        if count != 1:
            sys.exit(f"volume_maps.py: {page.relative_to(ROOT)} needs one pair of map markers")
        if new == text:
            continue
        stale.append(page.name)
        if not args.check:
            page.write_text(new, encoding="utf-8")
    if args.check and stale:
        print(f"Out of date: {', '.join(stale)}. Run python3 instructors/tools/volume_maps.py")
        return 1
    print("volume maps: " + (f"wrote {', '.join(stale)}" if stale else "up to date"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
