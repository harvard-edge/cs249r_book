"""Footnote markers go right after a term or its punctuation, in body text.

Bad: ``cost[^fn-a].``, ``cost. [^fn-a]``, ``"cost[^fn-a]"``, ``[@key][^fn-a]``,
``[^fn-a][^fn-b]``, and any marker in a table, caption, callout title, or box.

Good: ``cost.[^fn-a]``

Inside a box, LaTeX cannot place the margin note. The punctuation rules follow
CMOS §14.19 and §14.26.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page

_MARK = r"\[\^fn-[\w-]+\]"
_MARKER = re.compile(_MARK)
_DEFINITION = re.compile(r"^\[\^(fn-[\w-]+)\]:")
_COLON_FIRST = re.compile(rf"^:\s*{_MARK}")
_INLINE_NOTE = re.compile(r"\^\[[^\]]+\]")
_INLINE_CODE = re.compile(r"`[^`]*`")
_AFTER_CITATION = re.compile(rf"(\[@[^\]\s]+\])\s*({_MARK})")
_BEFORE_PUNCTUATION = re.compile(rf"({_MARK})\s*([.,;:!?])")
_BEFORE_QUOTE = re.compile(rf"({_MARK})\s*([\"”])")
_SPACED = re.compile(rf"([.,;:!?])\s+({_MARK})")
_STACKED = re.compile(rf"({_MARK})\s*({_MARK})")

_LIST_ITEM = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+")
_TABLE_RULE = re.compile(r"^\|[\s\-:+]+\|")
_YAML_CAPTION = re.compile(r"^\s*(fig-cap|tbl-cap):")
_MARKDOWN_CAPTION = re.compile(r"^:\s*\*\*[^*]+\*\*:")
_TITLE = re.compile(r'^:{3,4}\s*\{.*title="([^"]*)"')

_DIV_OPEN = re.compile(r"^:{3,4}(?:\s*\{([^}]*)\}?|\s+\w)")
_DIV_CLOSE = re.compile(r"^:{3,4}\s*$")
# These divs only add spacing in LaTeX, so a footnote inside one works.
_UNBOXED_DIVS = {".fallacy-pitfall"}


def find(page: Page) -> Iterator[Finding]:
    """Report each marker or definition that is somewhere it should not be."""
    boxes: list[bool] = []  # one entry per open div: does it box its content?
    outer_line = 0
    for index, line in enumerate(page.lines):
        text = line.strip()
        opening = _DIV_OPEN.match(text)
        if opening:
            boxes.append(not _UNBOXED_DIVS & set((opening[1] or "").split()))
            if len(boxes) == 1:
                outer_line = index + 1
        elif boxes and _DIV_CLOSE.match(text):
            boxes.pop()

        number = index + 1
        definition = _DEFINITION.match(text)
        yield from _bad_syntax(number, line)
        if definition:
            yield from _interrupted_list(page.lines, index, definition[1])
        else:
            yield from _bad_neighbor(number, line)
        yield from _forbidden_place(number, line)
        if any(boxes) and outer_line != number:
            for marker in _MARKER.findall(line):
                yield _error(
                    number, "footnote_in_div", text,
                    f"Footnote {marker} inside div block (started line {outer_line})",
                )


def _error(line: int, code: str, context: str, message: str) -> Finding:
    """Build a finding with the context trimmed to 80 characters."""
    return Finding(line=line, code=code, message=message, context=context[:80])


def _bad_syntax(number: int, line: str) -> Iterator[Finding]:
    """Report inline notes, markers attached to a citation, and a misplaced colon."""
    # Hide inline code first: the regex `^[0-9]+` is not a footnote.
    visible = _INLINE_CODE.sub(lambda code: " " * len(code[0]), line)
    for note in _INLINE_NOTE.finditer(visible):
        yield _error(
            number, "inline_footnote", note[0],
            "Inline footnote syntax; use [^fn-name] reference format",
        )
    for match in _AFTER_CITATION.finditer(line):
        yield _error(
            number, "footnote_after_citation", match[0],
            f"Footnote {match[2]} placed immediately after citation {match[1]}; the marker "
            "should anchor to the concept term it elaborates, not the bibliographic "
            "reference. Move the marker leftward onto the term (see book-prose.md §5).",
        )
    if _COLON_FIRST.match(line.strip()):
        yield _error(
            number, "footnote_def_colon_prefix", line.strip(),
            "Footnote definition starts with ':[^fn-name]'; use canonical '[^fn-name]:' syntax",
        )


def _bad_neighbor(number: int, line: str) -> Iterator[Finding]:
    """Report markers on the wrong side of punctuation, or next to another marker."""
    text = line.strip()
    for match in _BEFORE_PUNCTUATION.finditer(line):
        yield _error(
            number, "footnote_inside_punctuation", text,
            f"Footnote {match[1]} placed before punctuation '{match[2]}'; "
            "move marker after punctuation per CMOS §14.19/§14.26",
        )
    for match in _BEFORE_QUOTE.finditer(line):
        yield _error(
            number, "footnote_inside_quote", text,
            f"Footnote {match[1]} placed before closing quotation mark '{match[2]}'; "
            "move marker after quote per CMOS §14.19/§14.26",
        )
    for match in _SPACED.finditer(line) if not text.startswith("#") else ():
        yield _error(
            number, "footnote_spaced_from_punctuation", text,
            f"Footnote {match[2]} separated from preceding punctuation '{match[1]}' "
            "by whitespace; remove space per CMOS §14.19/§14.26",
        )
    for match in _STACKED.finditer(line):
        yield _error(
            number, "footnote_stacked_markers", text,
            f"Stacked footnote markers {match[1]}{match[2]}; "
            "unstack markers across distinct terms",
        )


def _forbidden_place(number: int, line: str) -> Iterator[Finding]:
    """Report markers in a table row, a caption, or a callout title."""
    text = line.strip()
    markers = _MARKER.findall(line)
    if text.startswith("|") and text.count("|") >= 2 and not _TABLE_RULE.match(text):
        for marker in markers:
            yield _error(number, "footnote_in_table", text, f"Footnote {marker} in table cell")
    if _YAML_CAPTION.match(line):
        kind = "figure" if "fig-cap" in line else "table"
        for marker in markers:
            yield _error(
                number, f"footnote_in_{kind}_caption", text, f"Footnote {marker} in {kind} caption"
            )
    if _MARKDOWN_CAPTION.match(line):
        for marker in markers:
            yield _error(
                number, "footnote_in_markdown_caption", text,
                f"Footnote {marker} in markdown caption",
            )
    title = _TITLE.match(text)
    for marker in _MARKER.findall(title[1]) if title else ():
        yield _error(
            number, "footnote_in_callout_title", text,
            f"Footnote {marker} in callout title (breaks LaTeX)",
        )


def _interrupted_list(lines: list[str], index: int, footnote: str) -> Iterator[Finding]:
    """Report a definition between two items of one list, which splits the list."""
    before = _item_above(lines, index)
    after = _item_below(lines, index)
    if before is not None and after is not None:
        yield _error(
            index + 1, "footnote_def_interrupts_list", lines[index].strip(),
            f"Footnote definition [^{footnote}]: appears between list items (previous item "
            f"line {before + 1}, next item line {after + 1}). Move the definition after the "
            "complete Markdown list so Pandoc preserves the list structure.",
        )


def _item_above(lines: list[str], index: int) -> Optional[int]:
    """Return the index of the list item this position continues, if any."""
    for above in range(index - 1, -1, -1):
        text = lines[above].strip()
        if not text:
            continue
        if _DEFINITION.match(text) or text.startswith(("#", ":::", "```", "|")):
            return None
        if _LIST_ITEM.match(lines[above]):
            return above
        if not lines[above].startswith((" ", "\t")):
            return None
    return None


def _item_below(lines: list[str], index: int) -> Optional[int]:
    """Return the index of the next list item, if one comes before any other text."""
    for below in range(index + 1, len(lines)):
        text = lines[below].strip()
        if not text or _DEFINITION.match(text):
            continue
        if _LIST_ITEM.match(lines[below]):
            return below
        if not lines[below].startswith((" ", "\t")):
            return None
    return None


CHECK = Check(
    group="footnotes",
    name="placement",
    report_name="footnote-placement",
    description="Check footnotes in forbidden locations and citation-adjacent placements",
    find=find,
)
