"""Sentences and code spans, shared by the checks in this topic."""

from __future__ import annotations

import re
from enum import Enum

_CODE_SPAN = re.compile(r"`[^`]+`")
_INDEX_TAGS_AT_END = re.compile(r"(\s*\\index\{[^}]*\})+\s*$")
_INDEX_TAG = re.compile(r"\\index\{[^}]*\}")
# A bold label that opens a paragraph, a list item, or a checkbox item.
_BOLD_LABEL = re.compile(r"(?:[-*+]\s+(?:\[[ xX]\]\s+)?|\d+[.)]\s+)?\*\*[^*]+\*\*")


class Position(Enum):
    """Where in a sentence a reference sits. ``UNCLEAR`` is never reported."""

    START = "start"
    MIDDLE = "middle"
    UNCLEAR = "unclear"


def without_code_spans(line: str) -> str:
    """Remove `` `code` `` from a line, so that examples of a mistake are not reported."""
    return _CODE_SPAN.sub("", line)


def around(text: str, match: re.Match[str], before: int, after: int) -> str:
    """Return the match with some of the text on either side of it."""
    return text[max(0, match.start() - before) : match.end() + after].strip()


def sentence_position(lines: list[str], number: int, start: int, end: int) -> Position:
    """Tell whether the reference at columns ``start:end`` of a line opens a sentence.

    ``number`` is the line number, from 1.
    """
    line = lines[number - 1]
    before = line[:start].rstrip()
    if not before:
        return _position_after_line(lines[number - 2].strip() if number > 1 else "")
    last = before[-1]
    if last in ".?!":
        return Position.START
    if last == "(":  # "(see @sec-x)", but "It holds. (@Sec-x shows why.)"
        return Position.START if before[:-1].rstrip()[-1:] in (*".?!",) else Position.MIDDLE
    if last in ",;" or last.islower() or last.isdigit():
        return Position.MIDDLE
    if last == ":":
        return _position_after_colon(before[:-1], line[end:].strip())
    return Position.UNCLEAR  # after a capital letter, a dash, or other punctuation


def _position_after_line(previous: str) -> Position:
    """Place a reference that opens a line, given the line above it."""
    previous = _INDEX_TAGS_AT_END.sub("", previous)
    if (
        not previous
        or previous[-1] in ".?!"
        or previous.startswith("#")
        or previous.endswith(":::")
    ):
        return Position.START
    if previous[-1].islower() or previous[-1].isdigit() or previous[-1] in ",;":
        return Position.MIDDLE
    return Position.UNCLEAR


def _position_after_colon(before: str, after: str) -> Position:
    """Place a reference that follows a colon.

    A sentence follows a bold label ("**Setup**: @Fig-x shows"); a clause follows a
    colon in running text ("as follows: @fig-x shows").
    """
    if not after or after[0] in ".,;:)]":
        return Position.UNCLEAR
    if _BOLD_LABEL.fullmatch(_INDEX_TAG.sub("", before).strip()):
        return Position.START
    return Position.MIDDLE
