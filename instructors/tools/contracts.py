#!/usr/bin/env python3
"""Write the question pages of the Instructor Hub from the contracts in the book.

One page per volume, instructors/volN-questions.qmd: the question the volume
answers, then a map of its parts and chapters with a line that leads from each part
to the next. A chapter opens in place to show its answer and its sections. Each
point of the answer names the sections that support it, from the Supplies field of
their contracts. The text above the markers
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


def read_contracts() -> dict:
    """Every volume's contracts, from binder. Stops with binder's message if a chapter fails its check."""
    command = [sys.executable, str(ROOT / "binder" / "binder"), "info", "contracts", "--all", "--json"]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"contracts.py: binder info contracts failed\n{done.stderr or done.stdout}")
    return json.loads(done.stdout)["volumes"]


def row(kind: str, anchor: str, number: str, title: str, question: str) -> list:
    """The opening of a chapter or a section: the line that is always visible."""
    return [f'<details class="qs-row qs-{kind}" id="{anchor}">',
            f'<summary><span class="qs-num">{number}</span> <span class="qs-title">{plain(title)}</span> '
            f'<span class="qs-q">{plain(question)}</span></summary>']


def section_links(num: int, numbers: list) -> str:
    """Links to sections in the order of the book, with a run of three or more as its two ends."""
    runs = [[numbers[0]]]
    for number in numbers[1:]:
        if number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    link = '<a href="#sec-{0}-{1}">{0}.{1}</a>'.format
    return ", ".join(f"{link(num, run[0])}\u2013{link(num, run[-1])}" if len(run) > 2 else
                     ", ".join(link(num, number) for number in run) for run in runs)


def chapter_answer(num: int, contract: dict) -> list:
    """The points of a chapter's answer, each with links to the sections that support it."""
    lines = ['<p class="qs-head" aria-hidden="true"><span>Answer</span> <span>Sections</span></p>',
             '<ul class="qs-answer">']
    for part, point in enumerate(contract["fields"]["Answer"], start=1):
        numbers = [section["number"] for section in contract["sections"] if part in section["fields"]["Supplies"]]
        lines.append(f'<li><span>{plain(point)}</span> '
                     f'<span class="qs-from"><span>Section{"s" * (len(numbers) > 1)}</span> '
                     f'{section_links(num, numbers)}</span></li>')
    return [*lines, "</ul>"]


def chapter_lines(num: int, url: str, contract: dict) -> list:
    """A chapter: its question, and inside it the answer and the sections in the order of the book."""
    lines = [*row("chapter", f"ch-{num:02d}", str(num), contract["title"], contract["fields"]["Question"]),
             '<div class="qs-inside">', '<div class="qs-panel">', *chapter_answer(num, contract),
             f'<p><a href="{html.escape(url)}">Read chapter {num}</a></p>', "</div>"]
    for section in contract["sections"]:
        number, fields = section["number"], section["fields"]
        link = f'{url}#{section["id"]}' if section["id"] else url
        lines += [*row("section", f"sec-{num}-{number}", f"{num}.{number}", section["title"], fields["Question"]),
                  f'<p>{plain(fields["Answer"])} <a href="{html.escape(link)}">Read section {num}.{number}</a></p>',
                  "</details>"]
    return [*lines, "</div>", "</details>"]


def chapters_by_part(vol: str, volume: dict) -> list:
    """The volume in reading order, as (part, [(number, link, contract), ...]).

    A part of one chapter, such as the Introduction, is shown as a chapter that stands alone.
    """
    contracts = {contract["chapter"]: contract for contract in volume["chapters"]}
    parts, urls = lectures.book_parts(vol), lectures.book_chapters(vol)
    rows = []
    for num, chapter in enumerate(lectures.canonical_chapters(vol), start=1):
        if chapter not in urls:
            sys.exit(f"contracts.py: books/config/_quarto-html-{vol}.yml does not list {chapter}")
        rows.append((parts.get(chapter, ""), (num, urls[chapter], contracts[chapter])))
    groups = [(part, [row for _, row in found]) for part, found in groupby(rows, key=lambda row: row[0])]
    followed = [part for part, chapters in groups if len(chapters) > 1][:-1]
    if sorted(volume["fields"]["Next"]) != sorted(followed):
        sys.exit(f"contracts.py: books/config/volume-questions.yml: {vol}: Next needs a line for each of "
                 f"these parts and no other: {', '.join(followed)}")
    return groups


def volume_block(vol: str, volume: dict) -> str:
    fields = volume["fields"]
    points = "".join(f"<li>{plain(point)}</li>" for point in fields["Answer"])
    lines = [f'<div class="qs-volume qs-{vol}">',
             f'<p class="qs-volume-q" role="heading" aria-level="2">{plain(fields["Question"])}</p>',
             f'<p class="qs-brief">{plain(fields["Brief"])}</p>',
             f'<details class="qs-full"><summary>The volume\u2019s answer in full</summary><ul>{points}</ul></details>',
             '<p class="qs-controls"><button type="button" class="btn btn-sm btn-outline-secondary" '
             'id="qs-toggle">Show all answers</button></p>']
    for part, chapters in chapters_by_part(vol, volume):
        alone = len(chapters) == 1
        lines.append(f'<div class="qs-part{" qs-alone" * alone}">')
        if not alone:
            lines.append(f'<p class="qs-part-name" role="heading" aria-level="2">{plain(part)}</p>')
        for chapter in chapters:
            lines += chapter_lines(*chapter)
        lines.append("</div>")
        if part in fields["Next"]:
            lines.append(f'<p class="qs-next">{plain(fields["Next"][part])}</p>')
    return "\n".join(["<!-- questions:start -->", "```{=html}", *lines, "</div>", "```", "<!-- questions:end -->"])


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
