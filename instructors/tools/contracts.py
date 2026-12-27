#!/usr/bin/env python3
"""Write the question pages of the Instructor Hub from the outlines in the book.

One page per volume, instructors/volN-questions.qmd: the question the volume
answers, then each chapter's question, then each section's, every one with its
answer. The text above the markers
    <!-- questions:start -->  and  <!-- questions:end -->
is edited by hand. Everything between them is generated.

Nothing here is written twice. The chapter and section questions and answers are
the contract blocks in books/volN/<chapter>/<chapter>.qmd, read by
binder/cli/core/contract_blocks.py. The volume's question and answer are in
books/config/volume-questions.yml. The parts, the chapter order, and the links
to the book come from slides/tools/lectures.py, as they do for the volume maps.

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
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HUB = ROOT / "instructors"
sys.path.insert(0, str(ROOT))

from binder.cli.core import contract_blocks  # noqa: E402

spec = importlib.util.spec_from_file_location("lectures", ROOT / "slides" / "tools" / "lectures.py")
lectures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lectures)

VOLUMES = ("vol1", "vol2", "vol3", "vol4")
MARKERS = re.compile(r"<!-- questions:start -->.*?<!-- questions:end -->", re.S)


def plain(text: str) -> str:
    """One line of outline text as HTML. Stops on markup the page would show raw."""
    text = html.escape(" ".join(text.split()).replace("'", "\u2019"), quote=False)
    text = re.sub(r"\$\^(\w+)\$", r"<sup>\1</sup>", text)  # the C$^3$ of a section title
    if re.search(r"[$\\`]", text):
        sys.exit(f"contracts.py: cannot show this markup on the page: {text}")
    return text


def numbered(parts: list) -> str:
    return "<ol>" + "".join(f"<li>{plain(part)}</li>" for part in parts) + "</ol>"


def read_chapter(vol: str, chapter: str) -> tuple:
    """The outline of one chapter, and its body sections with their numbers in the book."""
    path = ROOT / "books" / vol / chapter / f"{chapter}.qmd"
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    outline = contract_blocks.read_outline(text)
    problems = [f"line {line}: {what}" for block in outline.blocks for line, what in block.problems]
    if not outline.chapter:
        problems.append("the chapter has no contract block")
    elif not (outline.chapter.text("Question") and outline.chapter.fields.get("Answer")):
        problems.append("the chapter's block has no Question or no Answer")
    sections, number = [], 0
    for section in outline.sections:
        if ".unnumbered" not in lines[section.line - 1]:
            number += 1
        if section.is_fixed:
            continue
        block = section.block
        if not (block and block.text("Question") and block.text("Answer")):
            problems.append(f"line {section.line}: '{section.title}' has no Question or no Answer")
        sections.append((number, section))
    if problems:
        sys.exit(f"contracts.py: {path.relative_to(ROOT)}\n  " + "\n  ".join(problems))
    return outline, sections


def chapter_lines(num: int, url: str, level: int, outline, sections: list) -> list:
    """One chapter: a Markdown heading, so that it is in the page's contents, then its list."""
    title = outline.title.replace("&", "\\&")
    lines = [f'{"#" * level} {num}. {title} {{#ch-{num:02d} .qs-chapter}}', "", "```{=html}",
             '<details class="qs-answer">',
             f'  <summary>{plain(outline.chapter.text("Question"))}</summary>',
             f'  {numbered(outline.chapter.fields["Answer"])}',
             f'  <p><a href="{html.escape(url)}">Read the chapter</a></p>',
             "</details>", '<div class="qs-sections">']
    for number, section in sections:
        link = f"{url}#{section.identifier}" if section.identifier else url
        lines += ["  <details>",
                  f'    <summary><span class="qs-num">{num}.{number}</span>'
                  f'<span class="qs-title">{plain(section.title)}</span> '
                  f'<span class="qs-q">{plain(section.block.text("Question"))}</span></summary>',
                  f'    <p>{plain(section.block.text("Answer"))} '
                  f'<a href="{html.escape(link)}">Read section {num}.{number}</a></p>',
                  "  </details>"]
    return [*lines, "</div>", "```", ""]


def volume_block(vol: str) -> str:
    volume = yaml.safe_load((ROOT / "books/config/volume-questions.yml").read_text(encoding="utf-8"))[vol]
    lines = ["<!-- questions:start -->", "```{=html}", f'<div class="qs-volume qs-{vol}">',
             f'  <p class="qs-volume-q">{plain(volume["Question"])}</p>',
             f'  {numbered(volume["Answer"])}', "</div>",
             '<p class="qs-controls"><button type="button" class="btn btn-sm btn-outline-secondary" '
             'id="qs-toggle" aria-pressed="false">Show all answers</button></p>',
             "```", ""]
    parts, urls, current = lectures.book_parts(vol), lectures.book_chapters(vol), None
    for num, chapter in enumerate(lectures.canonical_chapters(vol), start=1):
        if chapter not in urls:
            sys.exit(f"contracts.py: books/config/_quarto-html-{vol}.yml does not list {chapter}")
        outline, sections = read_chapter(vol, chapter)
        part = parts.get(chapter, "")
        alone = part == outline.title  # Introduction and Conclusion stand outside the parts
        if part != current and not alone:
            lines += [f"## {part}", ""]
        current = part
        lines += chapter_lines(num, urls[chapter], 2 if alone else 3, outline, sections)
    return "\n".join([*lines, "<!-- questions:end -->"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if a page is out of date")
    args = parser.parse_args()
    stale = []
    for vol in VOLUMES:
        page = HUB / f"{vol}-questions.qmd"
        if not page.exists():
            continue
        text = page.read_text(encoding="utf-8")
        block = volume_block(vol)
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
