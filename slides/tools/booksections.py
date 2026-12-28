#!/usr/bin/env python3
"""Give the decks the book's section numbers, so that no slide types one.

A slide points at a section by the label the chapter gives it, such as
{#sec-storage-tier3-pfs}. The label stays the same when the section moves:

    \\bookref{sec-storage-tier3-pfs}     Storage Systems, §4.3.5
    \\booksec{sec-storage-tier3-pfs}     §4.3.5
    \\bookref{sec-data-storage}          Storage Systems

A heading without a label goes by its chapter's folder and its words, as in
\\booksec{perception:camera-calibration}. Rewording that heading changes the
name, and --check then lists the slides to update.

This script reads the chapters in the order of books/config/_quarto-pdf-volN.yml,
numbers their headings the way Quarto does (to three levels), and writes one
file per volume, assets/kit/volN/booksections.tex, which the theme loads. A
label that is not in the file stops the build of the deck that names it.

Usage: python3 slides/tools/booksections.py            write the four files
       python3 slides/tools/booksections.py --check    fail if a file is out of
                                                       date, or a deck names a
                                                       label the book lacks
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VOLUMES = ("vol1", "vol2", "vol3", "vol4")
HEADING = re.compile(r"^(#{1,3})\s+(.*?)\s*(\{[^{}]*\})?\s*$")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
USE = re.compile(r"\\book(?:ref|sec)\{([^{}]*)\}")


def chapters(vol, root=ROOT):
    config = (root / "books" / "config" / f"_quarto-pdf-{vol}.yml").read_text(encoding="utf-8")
    found = re.findall(rf"^\s*-\s*[\"']?{vol}/(\d+_[^/\s'\"]+/[^\s'\"]+\.qmd)", config, re.M)
    return [root / "books" / vol / rel for rel in dict.fromkeys(found)]


def name_of(path, title):
    """The name of a heading that has no label: chapter folder and title words."""
    words = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return f"{path.stem.split('_', 1)[1].replace('_', '-')}:{words}"


def headings(path, number):
    """(number, label, title) of each numbered heading, the chapter first."""
    fence, h2, h3 = None, 0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        mark = FENCE.match(line)
        if mark:
            if fence is None:
                fence = mark[1]
            elif mark[1].startswith(fence):
                fence = None
            continue
        match = None if fence else HEADING.match(line)
        if not match:
            continue
        level, title, attributes = len(match[1]), match[2], match[3] or ""
        if re.search(r"\.unnumbered|\{-\}|\s-[\s}]", attributes):
            continue
        label = re.search(r"#([^\s}]+)", attributes)
        if level == 1:
            value = str(number)
        elif level == 2:
            h2, h3 = h2 + 1, 0
            value = f"{number}.{h2}"
        else:
            h3 += 1
            value = f"{number}.{h2}.{h3}"
        yield value, label[1] if label else name_of(path, title), title


def sections(vol, root=ROOT):
    """label -> (number, chapter title, section title)"""
    out = {}
    for number, path in enumerate(chapters(vol, root), 1):
        chapter = None
        for value, label, title in headings(path, number):
            chapter = chapter or title
            if label in out:
                sys.exit(f"{path.relative_to(root)}: two headings are named {label}; give one a label")
            out[label] = (value, chapter, title)
    return out


def rendered(vol):
    lines = ["% The book's section numbers, by label. Written by slides/tools/booksections.py from",
             "% the chapters; do not edit. Slides use them through \\bookref and \\booksec."]
    for label, (value, chapter, _) in sections(vol).items():
        lines.append(f"\\mlsysbooksection{{{label}}}{{{value}}}{{{chapter.replace('&', chr(92) + '&')}}}")
    return "\n".join(lines) + "\n"


def main(check):
    problems = []
    for vol in VOLUMES:
        path = ROOT / "slides" / "assets" / "kit" / vol / "booksections.tex"
        text = rendered(vol)
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                problems.append(f"{path.relative_to(ROOT)} is out of date: run python3 slides/tools/booksections.py")
        else:
            path.write_text(text, encoding="utf-8")
        known = sections(vol)
        for deck in sorted((ROOT / "slides" / vol).glob("*/*.tex")):
            for number, line in enumerate(deck.read_text(encoding="utf-8").splitlines(), 1):
                for label in USE.findall(line):
                    if label not in known:
                        problems.append(f"{deck.relative_to(ROOT)}:{number}: the book has no section labeled {label}")
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
