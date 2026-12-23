"""A source note in a caption is written one way: ``Source: [@key].``

Bad: ``source: @smith2020``. Good: ``Source: [@smith2020].``
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.protected_contexts import LineWalker, is_python_chunk_option
from binder.topics.check import Check, Finding, Page

_IN_ASTERISKS = re.compile(r"\*[Ss]ource:[^*]*\*")
_NOTE = re.compile(r"\b[Ss]ource:\s*")
_BARE_KEY = re.compile(r"[Ss]ource:\s*@[^[]")
_TWO_BRACKETS = re.compile(r"[Ss]ource:\s*\[\[@")


def find(page: Page) -> Iterator[Finding]:
    """Report source notes with the wrong capital, period, brackets, or asterisks."""
    for line, state, number in LineWalker(page.text):
        if (
            state.in_yaml
            or state.in_code_fence
            or state.in_display_math
            or state.in_html_style_block
            or state.in_html_comment
            or is_python_chunk_option(line)
        ):
            continue
        for code, message in _problems(line):
            yield Finding(line=number, code=code, message=message, context=line[:160])


def _problems(line: str) -> Iterator[tuple[str, str]]:
    for _ in _IN_ASTERISKS.finditer(line):
        yield "asterisk_sources", "Source note is wrapped in asterisks"
    match = _NOTE.search(line)
    if not match or not _starts_a_note(line[: match.start()]):
        return
    note = _note_text(line, match.start())
    if note.startswith("source") and "Source:" not in line:
        yield "lowercase_sources", "Use capitalized 'Source:'"
    if not note.rstrip().endswith("."):
        yield "missing_periods", "Source note should end with a period"
    if ".." in note:
        yield "double_periods", "Source note contains a double period"
    if _BARE_KEY.match(note):
        yield "malformed_citations", "Put the citation in brackets: Source: [@key]."
    if _TWO_BRACKETS.match(note):
        yield "extra_brackets", "Source note has extra citation brackets"


def _starts_a_note(before: str) -> bool:
    """Return True at the start of a line or sentence, and False in "a common source:"."""
    before = before.rstrip()
    return not before or before[-1] in ".:!?*\"')]}"


def _note_text(line: str, start: int) -> str:
    """Return the note without the markup that follows it."""
    note = line[start:]
    in_attribute = line[:start].count('"') % 2 == 1  # fig-cap="... Source: [V](url)."
    if not in_attribute and "](" in note:  # ![Caption. Source: V.](image.svg)
        note = note.split("](")[0]
    else:
        note = note.split('"')[0]
    return note.split(" {#")[0]  # ": Caption. Source: V. {#tbl-x}"


CHECK = Check(
    group="sources",
    name="citations",
    report_name="sources",
    description="Source notes in captions read 'Source: [@key].'",
    find=find,
    note="source notes in captions read 'Source: [@key].'",
)
