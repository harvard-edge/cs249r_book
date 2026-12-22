r"""Find math, and the symbols a volume or chapter declares. Shared by this topic's checks.

``body_math`` follows Pandoc, which the book build uses:
``binder/tests/topics/notation/test_math_extraction.py`` compares the two.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Iterator

from binder.topics.check import Page

NOTATION_PAGE = "frontmatter/notation.qmd"

_FENCE = re.compile(r"\s*(```+|~~~+)")
_PSEUDOCODE = re.compile(r"\s*(```+|~~~+)\s*pseudocode\b")
_HEADING = re.compile(r"(#{1,6})\s+")
_DIV = re.compile(r"\s*:{3,}\s*\{.*\}\s*$")
_CAPTION = re.compile(r'\b(?:fig-cap|tbl-cap|lst-cap|title)="((?:[^"\\]|\\.)*)"')
_NOT_MATH = (
    re.compile(r"<!--.*?-->", re.DOTALL),
    re.compile(r"`[^`\n]*`"),
    re.compile(r'\{[^{}\n]*="[^"\n]*"[^{}\n]*\}'),
)
_FMT_MATH = re.compile(r"\bfmt_(display_)?math\s*\(")
# A Python string. Only the escape branch may take a backslash: when both could, an
# unterminated string took exponential time (CodeQL py/redos, 2026-12-18).
_STRING = re.compile(
    r"([rfRF]{0,2})(?:"
    r'("""|\'\'\')((?:\\.|(?!\2)[^\\])*?)\2'
    r'|(["\'])((?:\\.|(?!\4)[^\\\n])*?)\4)',
    re.DOTALL,
)
_LOCAL = re.compile(r"^notation-local:\s*\[(.*?)\]\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Math:
    """One piece of math. ``column`` is where its first dollar sign is."""

    line: int
    column: int
    text: str
    display: bool
    source: str = "body"  # or "caption", "fmt_math", "pseudocode", "quiz"
    section: str = ""


def page_math(page: Page) -> list[Math]:
    """Return all the math on a chapter or in a quiz file."""
    if page.path.endswith(".json"):
        return quiz_math(page.text)
    return chapter_math(page.text) + cell_math(page.text) + pseudocode_math(page.text)


def chapter_math(text: str) -> list[Math]:
    """Return the math in the body and in caption attributes, in page order."""
    prose, divs = _prose(text)
    headings = _sections(text.split("\n"), prose.split("\n"))
    found = [
        Math(line, column, math, display, "body", headings[line - 1])
        for line, column, math, display in _between_dollars(prose, text)
    ]
    for number, div in divs:
        for caption in _CAPTION.finditer(div):
            # Pandoc drops a backslash before punctuation in a quoted attribute.
            value = re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", caption[1])
            for _, column, math, display in _between_dollars(value, value):
                position = caption.start(1) + column
                found.append(Math(number, position, math, display, "caption", headings[number - 1]))
    return sorted(found, key=lambda math: (math.line, math.column))


def cell_math(text: str) -> list[Math]:
    """Return the LaTeX passed to ``fmt_math`` and ``fmt_display_math``."""
    found = []
    for call in _FMT_MATH.finditer(text):
        parts, end = [], call.end()
        while string := _STRING.match(text, _after_space(text, end)):
            prefix, body = string[1].lower(), string[3] if string[2] else string[5]
            if "f" in prefix:
                body = _without_fields(body)
            if "r" not in prefix:
                body = body.replace("\\\\", "\\")
            parts.append(body)
            end = string.end()
        if parts:
            line = text.count("\n", 0, call.start()) + 1
            found.append(Math(line, 1, "".join(parts), bool(call[1]), "fmt_math"))
    return found


def pseudocode_math(text: str) -> list[Math]:
    """Return the math in ``pseudocode`` blocks, which Pandoc reads as code."""
    found, end, section = [], "", ""
    for number, line in enumerate(text.split("\n"), 1):
        if not end:
            section = line.strip() if _HEADING.match(line) else section
            start = _PSEUDOCODE.match(line)
            end = start[1][:3] if start else ""
        elif line.strip().startswith(end):
            end = ""
        else:
            for _, column, math, display in _between_dollars(line, line):
                found.append(Math(number, column, math, display, "pseudocode", section))
    return found


def quiz_math(text: str) -> list[Math]:
    """Return the math in every string of a quiz file. ``section`` is the path to it."""

    def walk(node: Any, path: str) -> Iterator[Math]:
        if isinstance(node, (dict, list)):
            for key, value in node.items() if isinstance(node, dict) else enumerate(node):
                yield from walk(value, f"{path}/{key}")
        elif isinstance(node, str):
            for _, column, math, display in _between_dollars(node, node):
                yield Math(0, column, math, display, "quiz", path[1:])

    return list(walk(json.loads(text), ""))


def sections(page: Page, level: int) -> list[str]:
    """Return, for each line, the heading it is under, down to ``level``."""
    text = page.text.split("\n")
    return [heading.lstrip("#").strip() for heading in _sections(text, text, 2, level)]


def table_symbols(notation_page: Page) -> dict[str, int]:
    """Return the macros in the "Symbol" columns of a notation page, and their lines."""
    found = {}
    for number, _, symbol, _ in _table_cells(notation_page):
        found |= dict.fromkeys(re.findall(r"\\([A-Za-z]+)", symbol), number)
    return found


def without_symbol_columns(notation_page: Page) -> Page:
    """Return the page without the cells that ``table_symbols`` reads."""
    lines = list(notation_page.lines)
    for number, before, _, after in _table_cells(notation_page):
        lines[number - 1] = before + after
    return Page(notation_page.path, "\n".join(lines))


def local_symbols(page: Page) -> tuple[int, set[str]]:
    r"""Return the line and macros of ``notation-local: [\A, \B]`` in the front matter."""
    front = page.text.split("\n---", 1)[0] if page.text.startswith("---") else ""
    declared = _LOCAL.search(front)
    if not declared:
        return 1, set()
    line = front.count("\n", 0, declared.start()) + 1
    return line, set(re.findall(r"\\?([A-Z][A-Za-z]*)", declared[1]))


def without_front_matter(page: Page) -> list[tuple[int, str]]:
    """Return the numbered lines after the YAML at the top."""
    skipped = 0
    if page.text.startswith("---"):
        skipped = page.text.split("\n---", 1)[0].count("\n") + 2
    return list(enumerate(page.lines, 1))[skipped:]


def _table_cells(page: Page) -> Iterator[tuple[int, str, str, str]]:
    """Yield each table row's number, and the text before, in, and after "Symbol"."""
    column = 1
    for number, line in enumerate(page.lines, 1):
        if not line.lstrip().startswith("|"):
            column = 1
            continue
        cells = line.split("|")
        names = [re.sub(r"[*\s]", "", cell).lower() for cell in cells]
        if "symbol" in names and "$" not in line:
            column = names.index("symbol")
        elif len(cells) > column + 1:
            before, after = "|".join(cells[:column]), "|".join(cells[column + 1 :])
            yield number, before, cells[column], after


def _prose(text: str) -> tuple[str, list[tuple[int, str]]]:
    """Return the text with everything but prose blank, and the lines that open a div."""
    lines, divs = [], []
    in_front_matter, fence = text.split("\n", 1)[0] == "---", ""
    for number, line in enumerate(text.split("\n"), 1):
        is_prose = False
        if in_front_matter:
            in_front_matter = number == 1 or line.strip() not in ("---", "...")
        elif marker := _FENCE.match(line):
            if not fence:
                fence = marker[1][:3]
            elif line.strip().startswith(fence):
                fence = ""
        elif not fence and _DIV.match(line):
            divs.append((number, line))
        else:
            is_prose = not fence
        lines.append(line if is_prose else " " * len(line))
    prose = "\n".join(lines)
    for pattern in _NOT_MATH:
        prose = pattern.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), prose)
    return prose, divs


def _sections(lines: list[str], prose: list[str], first: int = 1, last: int = 6) -> list[str]:
    """Return the latest heading of level ``first`` to ``last`` at each line."""
    headings, current, in_code = [], "", False
    for line, seen in zip(lines, prose):
        if _FENCE.match(seen):
            in_code = not in_code
        elif (heading := _HEADING.match(seen)) and not in_code:
            current = line.strip() if first <= len(heading[1]) <= last else current
        headings.append(current)
    return headings


def _between_dollars(text: str, original: str) -> list[tuple[int, int, str, bool]]:
    """Return ``(line, column, math, display)`` for each span, by Pandoc's rules.

    A space cannot follow an opening ``$``. It pairs with the next ``$``, which closes
    the span unless a space comes before it or a digit after it. ``text`` may have parts
    of ``original`` blanked out; the math returned is from ``original``.
    """
    starts = [0, *accumulate(len(line) + 1 for line in text.split("\n"))]
    found = []

    def add(start: int, end: int, width: int) -> None:
        line = bisect_right(starts, start)
        math = original[start + width : end]
        found.append((line, start - starts[line - 1] + 1, math, width == 2))

    i = _next_dollar(text, 0)
    while i != -1:
        if text.startswith("$$", i):
            end = text.find("$$", i + 2)
            while end != -1 and _is_escaped(text, end):
                end = text.find("$$", end + 1)
            if end != -1:
                add(i, end, 2)
            i = _next_dollar(text, max(i, end) + 2)
            continue
        end = _next_dollar(text, i + 1)
        closes = (
            end != -1
            and not text[i + 1].isspace()
            and not text[end - 1].isspace()
            and not text[end + 1 : end + 2].isdigit()
            and "\n\n" not in text[i:end]
        )
        if closes:
            add(i, end, 1)
        i = _next_dollar(text, end + 1 if closes else i + 1)
    return found


def _next_dollar(text: str, start: int) -> int:
    """Return the position of the next dollar sign that is not escaped, or -1."""
    position = text.find("$", start)
    while position != -1 and _is_escaped(text, position):
        position = text.find("$", position + 1)
    return position


def _is_escaped(text: str, position: int) -> bool:
    """Return True if an odd number of backslashes comes before ``position``."""
    before = position
    while before and text[before - 1] == "\\":
        before -= 1
    return (position - before) % 2 == 1


def _after_space(text: str, start: int) -> int:
    """Return the position of the first character from ``start`` that is not a space."""
    while text[start : start + 1].isspace():
        start += 1
    return start


def _without_fields(body: str) -> str:
    """Return an f-string's fixed text, with 1 for each field: a value is not a symbol."""
    out, i = [], 0
    while i < len(body):
        if body[i : i + 2] in ("{{", "}}"):
            out.append(body[i])
            i += 2
        elif body[i] == "{":
            depth = 1
            while (i := i + 1) < len(body) and depth:
                depth += {"{": 1, "}": -1}.get(body[i], 0)
            out.append("1")
        else:
            out.append(body[i])
            i += 1
    return "".join(out)
