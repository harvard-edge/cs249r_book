"""Find inline Python, such as ``{python} x_str``, inside or beside inline math on one line."""

from __future__ import annotations

import re
from typing import List

_REFERENCE = re.compile(r"`\{python\}\s+([^`]+?)`")


def _is_escaped(text: str, idx: int) -> bool:
    """True when the character at ``idx`` follows an odd number of backslashes."""
    backslashes = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        backslashes += 1
        j -= 1
    return backslashes % 2 == 1


def _inline_math_spans(text: str) -> List[str]:
    """Return inline math spans from one Markdown source line."""
    spans: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith(r"\(", i) and not _is_escaped(text, i):
            end = text.find(r"\)", i + 2)
            if end == -1:
                i += 2
                continue
            spans.append(text[i:end + 2])
            i = end + 2
            continue

        if text[i] == "$" and not _is_escaped(text, i):
            if (i + 1 < n and text[i + 1] == "$") or (i > 0 and text[i - 1] == "$"):
                i += 1
                continue
            j = i + 1
            while j < n:
                if text[j] == "$" and not _is_escaped(text, j):
                    if (j + 1 < n and text[j + 1] == "$") or text[j - 1] == "$":
                        j += 1
                        continue
                    spans.append(text[i:j + 1])
                    i = j + 1
                    break
                j += 1
            else:
                i += 1
            continue

        i += 1
    return spans


def python_in_math(text: str) -> List[str]:
    """Return the inline math spans on a line that contain inline Python."""
    return [span for span in _inline_math_spans(text) if "{python}" in span]


_OPERATOR_AFTER = re.compile(
    r"\s*\$\\(times|approx|ll|gg|mu|le|ge|neq|pm|cdot|div)"
)
_DISPLAY_SUFFIXES = ("_str", "_math", "_eq", "_frac")


def python_beside_operator(text: str) -> List[str]:
    """Refs adjacent to LaTeX operators without a canonical display suffix."""
    refs: List[str] = []
    for match in _REFERENCE.finditer(text):
        after = text[match.end():]
        if not _OPERATOR_AFTER.match(after):
            continue
        expr = match.group(1).strip()
        name = expr.split("[", 1)[0].split("(", 1)[0].strip()
        final = name.split(".")[-1]
        if not final.endswith(_DISPLAY_SUFFIXES):
            refs.append(match.group(0))
    return refs
