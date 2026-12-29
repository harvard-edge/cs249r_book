r"""Figures and web addresses are valid in an EPUB.

An EPUB must be strict XML, and some readers refuse a whole book for one mistake. These
come from our own files, so it is quicker to find them before the build.

In an ``.svg`` file::

    aria-label="Loss<0x03>curve"        a control character, which XML does not allow
    <marker id="arrow"/> ... <marker id="arrow"/>       the same id twice

In a ``.bib`` file::

    url = {https://example.org/a\_b}    Bad: the backslash becomes part of the link
    url = {https://example.org/a_b}     Good
    url = {https://example.org/<1>}     Bad: write %3C and %3E

In a chapter (``.qmd``)::

    transformer/<wbr>diffusion          Bad: the rest of the chapter cannot be read
    transformer/<wbr/>diffusion         Good (the same holds for <br> with an attribute)
    <style> ... </style>                Bad: a style or hidden drawing for the web page
    ::: {.content-visible when-format="html:js"}        Good: around it, so the EPUB leaves it out

`format.py` can repair the figures and bibliographies: ``check epub --scope hygiene --fix``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.topics.check import Check, Finding, Page

SUFFIXES = (".svg", ".bib", ".qmd")
CONTROL = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
ARIA_LABEL = re.compile(r'aria-label="([^"]*)"')
URL_FIELD = re.compile(r"^(\s*(url|doi)\s*=\s*\{)([^{}]*)(\})", re.M)
_MARKER = re.compile(r'<marker\b[^>]*\bid="([^"]+)"')
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})\s*(.*?)\s*$")
_DIV = re.compile(r"^\s*:{3,}\s*(.*?)\s*$")
_WEB_ONLY = re.compile(r"\.content-visible\b[^}]*when-format=\"html:js\"")
_WEB_TAG = re.compile(r"^\s*<(style|svg)\b")
_OPEN_BREAK = re.compile(r"<(wbr\s*|br\s[^>]*[^/>\s]\s*)>")  # Pandoc itself closes a plain <br>
_BIB_RULES = (
    (r"\_", "bib-url-escape-underscore", r"contains BibTeX '\_' escape, which stays in the link"),
    (r"\%", "bib-url-escape-percent", r"contains BibTeX '\%' escape, which stays in the link"),
)


def is_address(field: str, value: str) -> bool:
    """Return False for a bare DOI such as ``10.1000/a_b``, which becomes a link later."""
    return field == "url" or "http" in value.lower()


def faults(name: str, text: str) -> Iterator[Finding]:
    """Yield the mistakes in the text of an ``.svg``, ``.bib``, or ``.qmd`` file called *name*."""
    search = {"bib": _in_bib, "qmd": _in_chapter}.get(name.rpartition(".")[2], _in_svg)
    for start, code, message, context in search(text):
        yield Finding(text.count("\n", 0, start) + 1, code, message, context[:80])


def _in_svg(text: str) -> Iterator[tuple[int, str, str, str]]:
    for label in ARIA_LABEL.finditer(text):
        found = CONTROL.findall(label[1])
        if found:
            names = ", ".join(f"U+{ord(character):04X}" for character in found[:3])
            message = f"SVG aria-label contains control character(s) {names}, which XML forbids"
            yield label.start(), "svg-c0", message, label[0]
    first: dict[str, int] = {}
    for marker in _MARKER.finditer(text):
        name = marker[1]
        if name in first:
            message = f'duplicate <marker id="{name}"/>; first defined at line {first[name]}'
            yield marker.start(), "svg-dupe-marker", message, marker[0]
        else:
            first[name] = text.count("\n", 0, marker.start()) + 1


def _in_bib(text: str) -> Iterator[tuple[int, str, str, str]]:
    for match in URL_FIELD.finditer(text):
        field, value = match[2], match[3]
        if not is_address(field, value):
            continue
        for escape, code, message in _BIB_RULES:
            if escape in value:
                yield match.start(2), code, f"{field}= value {message}", value
        if "<" in value or ">" in value:
            message = f"{field}= value contains raw '<' or '>'; write %3C and %3E"
            yield match.start(2), "bib-url-raw-angle", message, value


def _in_chapter(text: str) -> Iterator[tuple[int, str, str, str]]:
    """Find raw HTML that the web page accepts and an EPUB refuses."""
    divs: list[bool] = []  # one entry for each open div: is it only for the web page?
    fence = ""  # the marks that opened the current code block
    raw_html = False
    start = 0
    for line in text.splitlines(keepends=True):
        mark, div = _FENCE.match(line), _DIV.match(line)
        if fence:
            if mark and mark[1].startswith(fence) and not mark[2]:
                fence = ""
        elif mark:
            fence, raw_html = mark[1], mark[2] == "{=html}"
        elif div and div[1]:
            divs.append(bool(_WEB_ONLY.search(div[1])))
        elif div and divs:
            divs.pop()
        if (raw_html or not fence) and not any(divs):
            tag = _WEB_TAG.match(line)
            if tag:
                message = f'<{tag[1]}> reaches the EPUB; put it in a div with when-format="html:js"'
                yield start, "qmd-web-only-tag", message, line.strip()
            for match in _OPEN_BREAK.finditer(re.sub(r"`[^`]*`", lambda m: " " * len(m[0]), line)):
                yield start + match.start(), "qmd-open-break", "end this tag with />", match[0]
        start += len(line)


def find(page: Page) -> Iterator[Finding]:
    """Report the mistakes in one file."""
    yield from faults(page.path, page.text)


CHECK = Check(
    group="epub",
    name="hygiene",
    report_name="epub-hygiene",
    description="EPUB source hygiene (SVG, BibTeX, and chapter invariants)",
    find=find,
    suffix=SUFFIXES,
)
