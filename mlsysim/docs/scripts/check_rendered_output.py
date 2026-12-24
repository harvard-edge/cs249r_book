"""Fail the site build when a page publishes a warning, a crash, or a raw object.

A notebook cell can succeed and still print something no reader should see. This
reads the output of every executed cell in the built HTML.
"""

import os
import sys
from html.parser import HTMLParser
from pathlib import Path

UNWANTED = ("Warning:", "Traceback (most recent call last)", "Quantity(", "Metadata(", " object at 0x")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class CellOutput(HTMLParser):
    """Collect the text inside ``cell-output`` elements."""

    def __init__(self):
        super().__init__()
        self.depth = 0  # how many open tags lie between here and the output element
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag in VOID:
            return
        classes = (dict(attrs).get("class") or "").split()
        if self.depth or "cell-output" in classes:
            self.depth += 1

    def handle_endtag(self, tag):
        if self.depth and tag not in VOID:
            self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            self.text.append(data)


def check_pages(root, pages=None):
    """Return the number of pages read and one message per unwanted line.

    Reads every page under ``root`` unless ``pages`` lists the ones to read.
    """
    problems = []
    if pages is None:
        pages = [p for p in sorted(root.rglob("*.html")) if "site_libs" not in p.relative_to(root).parts]
    for path in pages:
        page = CellOutput()
        page.feed(path.read_text(encoding="utf-8"))
        for line in "".join(page.text).splitlines():
            if any(mark in line for mark in UNWANTED):
                problems.append(f"{path.relative_to(root)}: {line.strip()[:160]}")
    return len(pages), problems


def main():
    docs = Path(__file__).resolve().parents[1]
    root = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", docs / "_build")).resolve()
    # Quarto names the files it just wrote. Rendering one page should not report an older page.
    written = [Path(name).resolve() for name in os.environ.get("QUARTO_PROJECT_OUTPUT_FILES", "").splitlines()]
    count, problems = check_pages(root, [p for p in written if p.suffix == ".html"] or None)
    if problems:
        print("Published cell output needs cleaning:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    print(f"Checked cell output on {count} pages.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
