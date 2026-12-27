#!/usr/bin/env python3
"""Write the question pages of the Instructor Hub from the contracts in the book.

One page per volume, instructors/volN-questions.qmd: the question the volume
answers, a road map of its chapters, then each chapter's question, then each
section's, every one with its answer. The dots beside a section are the parts of
the chapter's answer that it supports, from the Supplies field of its contract. The text above the markers
    <!-- questions:start -->  and  <!-- questions:end -->
is edited by hand. Everything between them is generated.

This script only lays out the page. Binder reads the contract blocks, checks them, and
numbers the sections, and `binder info contracts --json` hands over the result
(binder/topics/contracts/README.md). The parts, the chapter order, and the links to the
book come from slides/tools/lectures.py, as they do for the volume maps.

A volume is written when its page exists. To add one, create the page with its
front matter, its introduction, and an empty pair of markers, add it to the menu
in _quarto.yml, and run this script. The page of an unreleased volume must also be
in the list of files that .github/workflows/instructors-publish-live.yml removes.

Usage: python3 instructors/tools/contracts.py           write the pages
       python3 instructors/tools/contracts.py --check   fail if a page is stale
"""

import argparse
import html
import importlib.util
import json
import re
import subprocess
import sys
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HUB = ROOT / "instructors"

spec = importlib.util.spec_from_file_location("lectures", ROOT / "slides" / "tools" / "lectures.py")
lectures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lectures)

VOLUMES = ("vol1", "vol2", "vol3", "vol4")
MARKERS = re.compile(r"<!-- questions:start -->.*?<!-- questions:end -->", re.S)


def plain(text: str) -> str:
    """One line of contract text as HTML. Stops on markup the page would show raw."""
    text = html.escape(" ".join(text.split()).replace("'", "\u2019"), quote=False)
    text = re.sub(r"\$\^(\w+)\$", r"<sup>\1</sup>", text)  # the C$^3$ of a section title
    if re.search(r"[$\\`]", text):
        sys.exit(f"contracts.py: cannot show this markup on the page: {text}")
    return text


def numbered(parts: list) -> str:
    return "<ol>" + "".join(f"<li>{plain(part)}</li>" for part in parts) + "</ol>"


def read_contracts() -> dict:
    """Every volume's contracts, from binder. Stops with binder's message if a chapter fails its check."""
    command = [sys.executable, str(ROOT / "binder" / "binder"), "info", "contracts", "--all", "--json"]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"contracts.py: binder info contracts failed\n{done.stderr or done.stdout}")
    return json.loads(done.stdout)["volumes"]


def supported_parts(supplies: list, count: int) -> str:
    """The dots of a section: one for each part of the chapter's answer, numbered if it supports it."""
    names = [str(part) for part in supplies]
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    dots = "".join(f"<b>{part}</b>" if part in supplies else "<i></i>" for part in range(1, count + 1))
    return (f'<span class="qs-parts"><span class="visually-hidden">Supports part{"s" * (len(names) > 1)} {listed} '
            f'of the answer.</span><span aria-hidden="true">{dots}</span></span>')


def chapter_lines(num: int, url: str, level: int, contract: dict) -> list:
    """One chapter: a Markdown heading, so that it is in the page's contents, then its list."""
    title = contract["title"].replace("&", "\\&")
    answer = contract["fields"]["Answer"]
    lines = [f'{"#" * level} {num}. {title} {{#ch-{num:02d} .qs-chapter}}', "", "```{=html}",
             '<details class="qs-answer">',
             f'  <summary>{plain(contract["fields"]["Question"])}</summary>',
             f'  {numbered(answer)}',
             f'  <p><a href="{html.escape(url)}">Read the chapter</a></p>',
             "</details>", '<p class="qs-key" aria-hidden="true">Supports answer part</p>',
             '<div class="qs-sections">']
    for section in contract["sections"]:
        number, fields = section["number"], section["fields"]
        link = f'{url}#{section["id"]}' if section["id"] else url
        lines += ["  <details>",
                  f'    <summary><span class="qs-num">{num}.{number}</span>'
                  f'<span class="qs-title">{plain(section["title"])}</span> '
                  f'<span class="qs-q">{plain(fields["Question"])}</span> '
                  f'{supported_parts(fields["Supplies"], len(answer))}</summary>',
                  f'    <p>{plain(fields["Answer"])} '
                  f'<a href="{html.escape(link)}">Read section {num}.{number}</a></p>',
                  "  </details>"]
    return [*lines, "</div>", "```", ""]


def road_map(groups: list) -> list:
    """The volume on one screen: a band for each part, with its chapters and their questions."""
    lines = ['  <ol class="qs-map" aria-label="Road map of the volume">']
    for part, chapters in groups:
        lines.append(f"    <li><p>{plain(part)}</p><ol>" if part else '    <li class="qs-alone"><ol>')
        lines += [f'      <li><a href="#ch-{num:02d}"><b>{num}. {plain(contract["title"])}</b> '
                  f'<span>{plain(contract["fields"]["Question"])}</span></a></li>'
                  for num, _, contract in chapters]
        lines.append("    </ol></li>")
    return [*lines, "  </ol>"]


def chapters_by_part(vol: str, volume: dict) -> list:
    """The volume in reading order, as (part, [(number, link, contract), ...]).

    The Introduction and the Conclusion stand outside the parts, so their part is "".
    """
    contracts = {contract["chapter"]: contract for contract in volume["chapters"]}
    parts, urls = lectures.book_parts(vol), lectures.book_chapters(vol)
    rows = []
    for num, chapter in enumerate(lectures.canonical_chapters(vol), start=1):
        if chapter not in urls:
            sys.exit(f"contracts.py: books/config/_quarto-html-{vol}.yml does not list {chapter}")
        contract, part = contracts[chapter], parts.get(chapter, "")
        rows.append(("" if part == contract["title"] else part, (num, urls[chapter], contract)))
    return [(part, [row for _, row in found]) for part, found in groupby(rows, key=lambda row: row[0])]


def volume_block(vol: str, volume: dict) -> str:
    groups = chapters_by_part(vol, volume)
    lines = ["<!-- questions:start -->", "```{=html}", f'<div class="qs-volume qs-{vol}">',
             f'  <p class="qs-volume-q">{plain(volume["fields"]["Question"])}</p>',
             *road_map(groups),
             '  <p class="qs-volume-a">The answer the chapters build</p>',
             f'  {numbered(volume["fields"]["Answer"])}', "</div>",
             '<p class="qs-controls"><button type="button" class="btn btn-sm btn-outline-secondary" '
             'id="qs-toggle">Show all answers</button></p>',
             "```", ""]
    for part, chapters in groups:
        if part:
            lines += [f"## {part}", ""]
        for num, url, contract in chapters:
            lines += chapter_lines(num, url, 3 if part else 2, contract)
    return "\n".join([*lines, "<!-- questions:end -->"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if a page is out of date")
    args = parser.parse_args()
    stale, contracts = [], read_contracts()
    for vol in VOLUMES:
        page = HUB / f"{vol}-questions.qmd"
        if not page.exists():
            continue
        text = page.read_text(encoding="utf-8")
        block = volume_block(vol, contracts[vol])
        new, count = MARKERS.subn(lambda _: block, text)
        if count != 1:
            sys.exit(f"contracts.py: {page.relative_to(ROOT)} needs one pair of questions markers")
        if new == text:
            continue
        stale.append(page.name)
        if not args.check:
            page.write_text(new, encoding="utf-8")
    if args.check and stale:
        print(f"Out of date: {', '.join(stale)}. Run python3 instructors/tools/contracts.py")
        return 1
    print("question pages: " + (f"wrote {', '.join(stale)}" if stale else "up to date"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
