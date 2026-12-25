#!/usr/bin/env python3
"""Link the lecture decks and the book chapters they teach, from one source.

The source of truth is the deck folders themselves: slides/volN/<deck>/ and
its lecture_map.yml (`chapter`, `lecture`, `title`, `subtitle`). A deck
without a lecture_map.yml falls back to its folder name for the chapter and
to the .tex (`chaptertitle=` or `\\title{}`) for the title. Deck folders
<NN>_<name> and <NN>b_<name> are Part 1 and Part 2 of chapter NN. Lecture 0
(the course overview) has no book chapter.

Each chapter's book URL comes from the book's own HTML config,
books/config/_quarto-html-volN.yml: Quarto renders a chapter listed there as
volN/<chapter>/<chapter>.qmd to volN/<chapter>/<chapter>.html under the
output directory, and the publish step (.github/scripts/flatten-vol-urls.sh)
moves volN/ up to the site root, so the page is served at
<site-url><chapter>/<chapter>.html. A deck that names a chapter the config
does not list stops the build.

Two outputs, both written at build time:

1. Slides site (default). The lecture list between the markers
       <!-- decks:start -->  and  <!-- decks:end -->
   in slides/volN.qmd: one row per chapter, grouped under the book's parts
   (the sections of the book's sidebar in the same HTML config),
   each lecture linking to its PDF, its PowerPoint file, and its source
   folder, and each chapter row linking to the chapter in the book and to
   its study sheet (studysheets/build.py names the sheet URL). Runs as
   the slides site's Quarto pre-render, so the page never carries a
   hand-typed deck list.

2. Book site (--manifest PATH). A JSON manifest, per volume and chapter
   folder, of the slides page anchor for that chapter and its lectures. Runs
   as a pre-render of each books/config/_quarto-html-volN.yml; the HTML
   filter books/shared/filters/inject_slides.lua reads it.

Usage: python3 tools/lectures.py                         (from slides/)
       python3 tools/lectures.py --check                 (verify slides/volN.qmd are current)
       python3 ../slides/tools/lectures.py --manifest _build/slides/lectures.json
                                                         (from books/)
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path

import importlib.util

import yaml

ROOT = Path(__file__).resolve().parents[1]
BOOKS = ROOT.parent / "books"
RELEASE = "https://github.com/harvard-edge/cs249r_book/releases/download/slides-latest"
SOURCE = "https://github.com/harvard-edge/cs249r_book/tree/dev/slides"

def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def book_parts(vol: str) -> dict:
    """Map chapter folder -> the heading it is listed under in the book.

    Read from the book's own sidebar in books/config/_quarto-html-volN.yml:
    a chapter inside a `section:` entry takes that section's name ("Part I:
    The Model"); a chapter listed on its own takes its sidebar text up to the
    first colon ("Introduction: The Causal Boundary" -> "Introduction").
    """
    config_file = BOOKS / "config" / f"_quarto-html-{vol}.yml"
    if not config_file.exists():
        return {}
    chapter = re.compile(rf"^{vol}/(\d+_[^/]+)/\1\.qmd$")
    out = {}

    def folder(entry) -> str:
        href = entry.get("href", "") if isinstance(entry, dict) else str(entry)
        found = chapter.match(str(href))
        return found.group(1) if found else ""

    sidebars = (read_yaml(config_file).get("website") or {}).get("sidebar") or []
    if isinstance(sidebars, dict):
        sidebars = [sidebars]
    for sidebar in sidebars:
        for entry in sidebar.get("contents") or []:
            if isinstance(entry, dict) and entry.get("section"):
                for sub in entry.get("contents") or []:
                    if folder(sub):
                        out[folder(sub)] = str(entry["section"])
            elif folder(entry) and isinstance(entry, dict):
                out[folder(entry)] = str(entry.get("text") or "").split(":")[0].strip()
    return out


def site_url(config: dict) -> str:
    url = str((config.get("website") or {}).get("site-url") or "")
    return url if url.endswith("/") else url + "/"


def canonical_chapters(vol: str) -> list[str]:
    """Ordered canonical chapter folders for *vol* from books/config/_quarto-pdf-{vol}.yml."""
    pdf_cfg = BOOKS / "config" / f"_quarto-pdf-{vol}.yml"
    if not pdf_cfg.exists():
        return []
    return re.findall(rf"^\s*-\s*{vol}/(\d+_[^/\s]+)/\1\.qmd\s*$", pdf_cfg.read_text(), flags=re.M)


def book_chapters(vol: str) -> dict:
    """Map chapter folder -> book page URL, in canonical _quarto-pdf-volN.yml order."""
    config_file = BOOKS / "config" / f"_quarto-html-{vol}.yml"
    if not config_file.exists():
        return {}
    config = read_yaml(config_file)
    base = site_url(config)
    chapter = re.compile(rf"^{vol}/((\d+_[^/]+)/\2)\.qmd$")
    html_urls = {}
    for qmd in (config.get("project") or {}).get("render") or []:
        found = chapter.match(str(qmd))
        if found:
            html_urls[found.group(2)] = f"{base}{found.group(1)}.html"
    canon = canonical_chapters(vol)
    if canon:
        return {ch: html_urls[ch] for ch in canon if ch in html_urls}
    return html_urls


def study_sheets(vol: str) -> dict:
    """Map chapter folder -> study-sheet URL, from the sheet build's own manifest logic."""
    spec = importlib.util.spec_from_file_location("studysheet_build",
                                                  ROOT.parent / "studysheets" / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    return {tex.parent.name: build.sheet_url(tex) for tex in build.sheets(vol)}


def deck_info(deck: Path, tex: Path) -> dict:
    data = {}
    m = deck / "lecture_map.yml"
    if m.exists():
        data = read_yaml(m)
    title = str(data.get("title") or "")
    subtitle = str(data.get("subtitle") or "")
    if not title:
        src = tex.read_text(errors="replace")
        for pat in (r"chaptertitle=\{([^}]*)\}", r"\\title\{([^}]*)\}"):
            found = re.search(pat, src)
            if found:
                title = found.group(1)
                break
    title = title or deck.name
    if not subtitle and ": " in title:
        title, subtitle = title.split(": ", 1)
    chapter = str(data.get("chapter") or re.sub(r"^(\d+)b_", r"\1_", deck.name))
    return {"deck": deck.name, "title": title, "subtitle": subtitle,
            "chapter": chapter, "lecture": str(data.get("lecture", deck.name.split("_")[0]))}


def lecture_links(vol: str, deck: str) -> dict:
    name = f"{vol}_{deck}"
    # notes: the student notes PDF (each slide with its notes below), released since 2026-11-23.
    return {"pdf": f"{RELEASE}/{name}.pdf", "notes": f"{RELEASE}/{name}-student-notes.pdf",
            "pptx": f"{RELEASE}/{name}.pptx", "source": f"{SOURCE}/{vol}/{deck}"}


def volume(vol: str, slides_page: str) -> list:
    """The chapters of one volume in canonical book order, each with its book URL and lectures."""
    book = book_chapters(vol)
    canon = canonical_chapters(vol)
    canon_index = {ch: idx for idx, ch in enumerate(canon, start=1)}
    sheets = study_sheets(vol)
    overview_decks = []
    by_chapter: dict[str, list[dict]] = {}
    for deck in sorted((ROOT / vol).iterdir()):
        tex = deck / f"{deck.name}.tex"
        num = re.match(r"(\d+)(b?)_", deck.name)
        if not deck.is_dir() or not tex.exists() or not num:
            continue
        info = deck_info(deck, tex)
        n = int(num.group(1))
        if n == 0:
            info["chapter"] = ""
            overview_decks.append(info)
            continue
        ch = info["chapter"]
        if ch not in book or (canon_index and ch not in canon_index):
            sys.exit(f"lectures.py: {vol}/{deck.name} names chapter "
                     f"'{ch}', which books/config/_quarto-pdf-{vol}.yml "
                     f"or _quarto-html-{vol}.yml does not list.")
        if canon_index and canon_index[ch] != n:
            sys.exit(f"lectures.py: {vol}/{deck.name} has folder prefix {n:02d}, "
                     f"but '{ch}' is chapter {canon_index[ch]:02d} in _quarto-pdf-{vol}.yml.")
        by_chapter.setdefault(ch, []).append(info)

    ordered_groups: list[tuple[int, list[dict]]] = []
    if overview_decks:
        ordered_groups.append((0, overview_decks))
    ordered_chapters = [ch for ch in canon if ch in by_chapter] if canon else sorted(by_chapter)
    for ch in ordered_chapters:
        n = canon_index.get(ch, int(ch.split("_", 1)[0]))
        ordered_groups.append((n, by_chapter[ch]))

    chapters = []
    for n, decks in ordered_groups:
        anchor = f"ch-{n:02d}"
        if len(decks) == 1:
            title = decks[0]["title"]
        else:
            title = re.split(r", Part \d", decks[0]["title"])[0]
        lectures = []
        for k, info in enumerate(decks, start=1):
            lec_anchor = f"lec-{n:02d}" + ("b" if k > 1 else "")
            lectures.append({**info, **lecture_links(vol, info["deck"]),
                             "label": f"Part {k}" if len(decks) > 1 else "",
                             "anchor": lec_anchor,
                             "slides_url": f"{slides_page}#{lec_anchor}"})
        chapters.append({"num": n, "chapter": decks[0]["chapter"], "title": title,
                         "book_url": book.get(decks[0]["chapter"], ""),
                         "sheet_url": sheets.get(decks[0]["chapter"], ""),
                         "anchor": anchor, "slides_url": f"{slides_page}#{anchor}",
                         "lectures": lectures})
    return chapters


def link_html(lec: dict) -> str:
    # 2026-11-23: three pills, ordered by what visitors open most: the deck to
    # project, the deck with its notes to study or prepare, and PowerPoint to
    # present. Source is a text link under the title (source_html).
    return (
        '<span class="lec-links">'
        f'<a href="{lec["pdf"]}" title="The deck for projection (PDF)">Slides</a>'
        f'<a href="{lec["notes"]}" title="Each slide with its notes below, for study or preparation (PDF)">Slides + notes</a>'
        f'<a href="{lec["pptx"]}" title="PowerPoint, with the speaker notes in presenter view">PowerPoint</a>'
        "</span>"
    )


def source_html(lec: dict) -> str:
    return f'<a class="ch-read" href="{lec["source"]}" title="LaTeX source and figure scripts">Source</a>'


SEP = '<span class="ch-sep" aria-hidden="true">·</span>'


def chapter_html(ch: dict) -> list:
    esc = html.escape
    meta_links = []
    if ch["book_url"]:
        meta_links.append(f'<a class="ch-read" href="{ch["book_url"]}">Read the chapter</a>')
    if ch.get("sheet_url"):
        meta_links.append(f'<a class="ch-read" href="{ch["sheet_url"]}">Study sheet{" (draft)" if "/studysheets-dev/" in ch["sheet_url"] else ""}</a>')
    read = f'<span class="ch-meta">{SEP.join(meta_links)}</span>' if meta_links else ""

    rows = [f'  <div class="ch" id="{ch["anchor"]}"><div class="ch-num">{ch["num"]}</div>'
            '<div class="ch-body">']
    lectures = ch["lectures"]
    if len(lectures) == 1:
        lec = lectures[0]
        sub = f'<span class="lec-sub">{esc(lec["subtitle"])}</span>' if lec["subtitle"] else ""
        read1 = f'<span class="ch-meta">{SEP.join(meta_links + [source_html(lec)])}</span>'
        rows.append(f'    <div class="lec" id="{lec["anchor"]}"><span class="lec-name">'
                    f'<span class="ch-title">{esc(ch["title"])}</span>{sub}{read1}</span>'
                    f'{link_html(lec)}</div>')
    else:
        rows.append(f'    <div class="ch-head"><span class="ch-title">{esc(ch["title"])}</span>'
                    f'{read}</div>')
        for lec in lectures:
            sub = f'<span class="lec-sub">{esc(lec["subtitle"])}</span>' if lec["subtitle"] else ""
            rows.append(f'    <div class="lec lec-part" id="{lec["anchor"]}"><span class="lec-name">'
                        f'<span class="part-tag">{lec["label"]}</span>{sub}'
                        f'<span class="ch-meta">{source_html(lec)}</span></span>'
                        f'{link_html(lec)}</div>')
    rows.append("  </div></div>")
    return rows


def page_block(chapters: list, vol: str) -> list:
    """Chapters in order, with a heading wherever the book's part changes.

    Lecture 0 (no book chapter) sits under the heading of the chapter after it.
    """
    parts = book_parts(vol)
    labels = [parts.get(ch["chapter"], "") for ch in chapters]
    for i in range(len(labels) - 2, -1, -1):
        if not chapters[i]["chapter"]:
            labels[i] = labels[i + 1]
    body = []
    current = None
    for ch, label in zip(chapters, labels):
        if label != current:
            if label:
                body.append(f'  <div class="part-head">{html.escape(label)}</div>')
            current = label
        body += chapter_html(ch)
    return body


def volumes() -> dict:
    base = site_url(read_yaml(ROOT / "_quarto.yml"))
    out = {}
    for page in sorted(ROOT.glob("vol[0-9].qmd")):
        vol = page.stem
        if (ROOT / vol).is_dir():
            out[vol] = volume(vol, f"{base}{vol}.html")
    return out


def write_pages(vols: dict, *, check: bool = False) -> int:
    stale = []
    for vol, chapters in vols.items():
        page = ROOT / f"{vol}.qmd"
        body = page_block(chapters, vol)
        if not body:
            continue
        block = "\n".join(["<!-- decks:start -->", "```{=html}",
                           '<div class="lecture-list">', *body, "</div>",
                           "```", "<!-- decks:end -->"])
        text = page.read_text()
        new = re.sub(r"<!-- decks:start -->.*?<!-- decks:end -->", lambda _: block,
                     text, flags=re.S)
        if new != text:
            stale.append(page.name)
            if not check:
                page.write_text(new)
        if not check:
            n = sum(len(ch["lectures"]) for ch in chapters)
            print(f"{page.name}: {n} decks")
    if check:
        if stale:
            print(f"Out of date: {', '.join(stale)}. Run python3 slides/tools/lectures.py")
            return 1
        print("lecture lists: up to date")
    return 0


def write_manifest(vols: dict, path: Path) -> None:
    manifest = {
        vol: {ch["chapter"]: {"title": ch["title"], "slides_url": ch["slides_url"],
                              "lectures": [{"label": lec["label"], "url": lec["slides_url"]}
                                           for lec in ch["lectures"]]}
              for ch in chapters if ch["chapter"]}
        for vol, chapters in vols.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    n = sum(len(v) for v in manifest.values())
    print(f"lectures.py: {n} chapters with lectures -> {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path,
                        help="write the book's JSON manifest here instead of the slides pages")
    parser.add_argument("--check", action="store_true",
                        help="fail if any slides/volN.qmd lecture list is out of date")
    args = parser.parse_args()
    vols = volumes()
    if args.manifest:
        write_manifest(vols, args.manifest)
        return 0
    return write_pages(vols, check=args.check)


if __name__ == "__main__":
    sys.exit(main())
