"""A built EPUB uses nothing that older readers do not support.

These are allowed in an EPUB, so epubcheck accepts them. But some readers fail on them::

    :root { --accent: #333; }            a CSS variable: ClearView did not open the book
    a { color: var(--accent); }          Good: a { color: #333; }
    <img src="https://example.org/a.png">       readers do not download files

Links to websites are fine.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from binder.topics.check import Check, Finding, Page

_WEB = r"((?:https?:|ftp:)?//[^\"]*)"
_IN_CSS = (
    (
        "smoke-css-custom-property-decl",
        re.compile(r"^\s*(--[\w-]+)\s*:", re.M),
        "CSS custom property declaration '{}'; older EPUB readers do not support these. "
        "Inline the value.",
    ),
    (
        "smoke-css-custom-property-use",
        re.compile(r"\bvar\(\s*(--[\w-]+)"),
        "var({}) reference; older EPUB readers do not support these. Inline the value.",
    ),
)
_IN_PAGES = tuple(
    (
        "smoke-external-resource",
        re.compile(pattern),
        "External resource reference: {}. EPUB readers do not download files. Put the file in "
        "the book or remove the reference.",
    )
    for pattern in (rf'\bsrc="{_WEB}"', rf'<link\b[^>]*\bhref="{_WEB}"')
)


def faults(epub: Path) -> Iterator[tuple[str, Finding]]:
    """Yield what older readers do not support, with the name of the file in the EPUB."""
    try:
        archive = zipfile.ZipFile(epub)
    except zipfile.BadZipFile:
        yield "", Finding(0, "smoke-bad-zip", "EPUB is not a valid zip archive")
        return
    with archive:
        for name in archive.namelist():
            rules = {".css": _IN_CSS, ".xhtml": _IN_PAGES}.get(Path(name).suffix, ())
            text = archive.read(name).decode("utf-8", "replace") if rules else ""
            for code, pattern, message in rules:
                for match in pattern.finditer(text):
                    line = text.count("\n", 0, match.start(1)) + 1
                    yield name, Finding(line, code, message.format(match[1]))


def inside(page: Page, found: Iterable[tuple[str, Finding]]) -> Iterator[tuple[Page, Finding]]:
    """Give each finding a path such as ``Book.epub!EPUB/text/ch001.xhtml``."""
    for name, finding in found:
        yield replace(page, path=f"{page.path}!{name}" if name else page.path), finding


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report what older readers do not support in the built EPUBs."""
    for page in pages:
        yield from inside(page, faults(page.file))


CHECK = Check(
    group="epub",
    name="smoke",
    report_name="epub-smoke",
    description="EPUB reader-compatibility smoke",
    find_across=find_across,
    suffix=".epub",
    binary=True,
    default=False,
)
