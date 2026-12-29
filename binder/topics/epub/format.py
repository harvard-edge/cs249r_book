"""Repair the mistakes that `source.py` finds. This changes no figure and no link."""

from __future__ import annotations

import re

from binder.topics.epub.source import ARIA_LABEL, CONTROL, URL_FIELD, is_address

_MARKER_BLOCK = re.compile(r'<marker\b[^>]*\bid="([^"]+)"[^>]*>(?:(?!<marker\b).)*?</marker>', re.S)
_IN_ADDRESSES = ((r"\_", "_"), (r"\%", "%"), ("<", "%3C"), (">", "%3E"))


def repaired(name: str, text: str) -> str:
    """Return the text of an ``.svg`` or ``.bib`` file called *name*, without the mistakes.

    A chapter comes back unchanged: where its web-only parts belong is for a person to decide.
    """
    if name.endswith(".qmd"):
        return text
    return _bib(text) if name.endswith(".bib") else _svg(text)


def _svg(text: str) -> str:
    text = ARIA_LABEL.sub(lambda label: CONTROL.sub("", label[0]), text)
    seen: set[str] = set()

    def keep_first(marker: re.Match[str]) -> str:
        if marker[1] in seen:
            return ""
        seen.add(marker[1])
        return marker[0]

    without = _MARKER_BLOCK.sub(keep_first, text)
    if without == text:
        return text
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", without)  # the blocks leave empty lines


def _bib(text: str) -> str:
    def repair(field: re.Match[str]) -> str:
        start, name, value, end = field.groups()
        if is_address(name, value):
            for wrong, right in _IN_ADDRESSES:
                value = value.replace(wrong, right)
        return f"{start}{value}{end}"

    return URL_FIELD.sub(repair, text)
