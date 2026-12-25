#!/usr/bin/env python3
"""Write the chapter list for the Study Sheets page (site/studysheets/index.qmd).

The list comes from the study-sheet manifest (studysheets/build.py --manifest),
so the page lists exactly the volumes and chapters published to the studysheets-latest
release. Only LIVE_VOLUMES appear. Output: site/studysheets/_sheets.md.

The output is committed as well as regenerated: Quarto resolves {{< include >}} before
pre-render runs, so a clean checkout without the file fails to render (2026-11-24).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

SITE = Path(__file__).resolve().parents[1]
REPO = SITE.parent
BUILD = REPO / "studysheets/build.py"
LECTURES = REPO / "slides/tools/lectures.py"
OUT = SITE / "studysheets/_sheets.md"
ROMAN = {"vol1": "I", "vol2": "II", "vol3": "III", "vol4": "IV"}


def volume_title(vol: str) -> str:
    config = yaml.safe_load((REPO / f"books/config/_quarto-html-{vol}.yml").read_text())
    return config["website"]["title"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="fail if site/studysheets/_sheets.md is out of date")
    args = parser.parse_args(argv)

    live = subprocess.run([sys.executable, str(BUILD), "--live-volumes"], check=True,
                          capture_output=True, text=True).stdout.split()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "manifest.json"
        subprocess.run([sys.executable, str(BUILD), "--manifest", str(path)], check=True,
                       capture_output=True)
        manifest = json.loads(path.read_text())
        slides_path = Path(tmp) / "lectures.json"
        subprocess.run([sys.executable, str(LECTURES), "--manifest", str(slides_path)], check=True,
                       capture_output=True, cwd=REPO / "slides")
        slides = json.loads(slides_path.read_text())

    lines: list[str] = []
    for vol in live:
        info = manifest[vol]["_volume"]
        lines += [f"## Volume {ROMAN[vol]}: {volume_title(vol)} {{#{vol}}}", ""]
        lines += [f"[All {info['count']} sheets in one PDF]({info['url']}) ({info['pages']} pages)"
                  f" · [Read Volume {ROMAN[vol]} online](https://mlsysbook.ai/{vol}/)", ""]
        # One table per volume, in book order, with a row for each part. Raw HTML,
        # because a Markdown table cannot hold a part heading across its columns.
        lines += ["```{=html}", f'<table class="sheet-table" aria-label="Volume {ROMAN[vol]} study sheets, chapters and slides">',
                  '<thead class="visually-hidden"><tr><th scope="col">Chapter</th><th scope="col">Links</th></tr></thead>',
                  "<tbody>"]
        last = ""
        for n, sheet in enumerate(info["sheets"], 1):
            title, chapter = html.escape(sheet["title"]), sheet["chapter"]
            if sheet["part"] and sheet["part"] != last:
                lines.append(f'<tr class="part"><th colspan="2" scope="rowgroup">{html.escape(sheet["part"])}</th></tr>')
            last = sheet["part"]
            links = [("Study sheet", sheet["url"]),
                     ("Chapter", f"https://mlsysbook.ai/{vol}/{chapter}/{chapter}.html")]
            if chapter in slides.get(vol, {}):
                links.append(("Slides", slides[vol][chapter]["slides_url"]))
            cells = " ".join(f'<a href="{html.escape(url)}" aria-label="{label}: {title}">{label}</a>'
                             for label, url in links)
            lines.append(f'<tr><th scope="row"><span>{n}</span> {title}</th><td>{cells}</td></tr>')
        lines += ["</tbody>", "</table>", "```", ""]
    rendered = "\n".join(lines)
    if args.check:
        current = OUT.read_text() if OUT.exists() else ""
        if current != rendered:
            print(f"Out of date: {OUT.relative_to(REPO)}. Run python3 site/scripts/build_studysheets.py")
            return 1
        print(f"build_studysheets.py: {OUT.relative_to(REPO)} up to date")
        return 0
    OUT.write_text(rendered)
    print(f"build_studysheets.py: {', '.join(live)} -> {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    if os.environ.get("TAXONOMY_ONLY") != "1":
        sys.exit(main())
