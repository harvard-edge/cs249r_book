#!/usr/bin/env python3
"""Write the volume map and overview pages of the Instructor Hub from the book sources.

One page per volume, instructors/volN-map.qmd. The text above the markers
    <!-- map:start -->  and  <!-- map:end -->
is edited by hand. The list between them is generated: every chapter in book
order under its part, with its title, its subtitle, the question that opens its
Purpose section, and links to the reading, the slides, and the study sheet.

The overview page, instructors/overview.qmd, shows all volumes side by side: every
chapter with its title and its subtitle, the question the chapter answers.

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
    decks = chapter.get("lectures") or []
    if len(decks) > 1:
        parts = ", ".join(link(deck["slides_url"], deck["label"]) for deck in decks)
        out.append(f"Slides ({parts})")
    elif chapter.get("slides_url"):
        out.append(link(chapter["slides_url"], "Slides"))
    if chapter.get("sheet_url"):
        draft = " (draft)" if "/studysheets-dev/" in chapter["sheet_url"] else ""
        out.append(link(chapter["sheet_url"], f"Study sheet{draft}"))
    return " · ".join(out)


def canonical_volume_chapters(vol: str, slide_chapters: list) -> list[dict]:
    """Iterate canonical book chapters from _quarto-pdf-volN.yml, attaching slide and study-sheet links."""
    by_slug = {ch["chapter"]: ch for ch in slide_chapters if ch.get("chapter")}
    book_urls = lectures.book_chapters(vol)
    sheet_urls = lectures.study_sheets(vol)
    out = []
    for idx, slug in enumerate(lectures.canonical_chapters(vol), start=1):
        if slug in by_slug:
            out.append(by_slug[slug])
        else:
            out.append({
                "num": idx,
                "chapter": slug,
                "book_url": book_urls.get(slug, ""),
                "sheet_url": sheet_urls.get(slug, ""),
                "slides_url": "",
                "lectures": [],
            })
    return out


def volume_block(vol: str, chapters: list) -> str:
    parts = lectures.book_parts(vol)
    lines, current = [], None
    for chapter in canonical_volume_chapters(vol, chapters):
        name = chapter["chapter"]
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


# One line per volume for the overview: its title and what it studies.
VOLUMES = {
    "vol1": ("Volume I", "Introduction to Machine Learning Systems", "One model on one machine"),
    "vol2": ("Volume II", "Scaling Machine Learning Systems", "A fleet of machines"),
    "vol3": ("Volume III", "Agentic Machine Learning Systems", "An agent that acts over many steps"),
    "vol4": ("Volume IV", "Physical AI", "A machine that senses and acts"),
}
UNRELEASED = ("vol3", "vol4")  # removed from the live site by .github/scripts/strip-unreleased.py


def overview_column(vol: str, chapters: list) -> list:
    number, title, scope = VOLUMES[vol]
    parts = lectures.book_parts(vol)
    lines = [f'  <section class="ov-vol ov-{vol}" aria-labelledby="ov-{vol}">',
             f'    <h2 class="ov-head no-anchor" id="ov-{vol}"><span class="ov-num">{number}</span> '
             f'<a href="{vol}-map.html">{title}</a></h2>',
             f'    <p class="ov-scope">{scope}</p>']
    current = None
    for chapter in canonical_volume_chapters(vol, chapters):
        name = chapter["chapter"]
        part = parts.get(name, "")
        if part != current:
            if current is not None:
                lines.append("    </ol>")
            lines += [f'    <h3 class="ov-part no-anchor">{html.escape(part)}</h3>', f'    <ol class="ov-list" start="{chapter["num"]}">']
            current = part
        text = chapter_text(vol, name)
        lines.append(f'      <li><a href="{html.escape(chapter["book_url"])}">{text["title"]}</a>'
                     f'<span class="ov-q">{text["subtitle"]}</span></li>')
    return lines + ["    </ol>", "  </section>"]


def overview_block(volumes: dict) -> str:
    lines = []
    for vol, chapters in volumes.items():
        if vol == UNRELEASED[0]:
            lines.append("<!-- unreleased:start (Volumes III and IV, staging only) -->")
        lines += overview_column(vol, chapters)
        if vol == UNRELEASED[-1]:
            lines.append("<!-- unreleased:end -->")
    return "\n".join(["<!-- map:start -->", "```{=html}", '<div class="overview">', *lines, "</div>", "```", "<!-- map:end -->"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if a page is out of date")
    args = parser.parse_args()
    stale = []
    volumes = lectures.volumes()
    blocks = {f"{vol}-map.qmd": volume_block(vol, chapters) for vol, chapters in volumes.items()}
    blocks["overview.qmd"] = overview_block(volumes)
    for name, block in blocks.items():
        page = HUB / name
        text = page.read_text(encoding="utf-8")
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
