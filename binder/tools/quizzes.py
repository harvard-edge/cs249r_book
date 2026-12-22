"""Fill a chapter's quiz file with the values its LEGO cells computed.

Quiz text refers to a value the way chapter prose does, as an inline
``{python} Class.value_str`` in backticks. The last cell of the chapter calls
``emit_quiz("vol1/<chapter>/<slug>_quizzes.json", globals())``, which resolves every reference and
writes the finished quiz into the document for ``inject_quizzes.lua`` to place.

A reference that does not resolve, or that names an unformatted value, raises,
so the build stops rather than printing a wrong or empty number.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

BOOKS = Path(__file__).resolve().parents[2] / "books"

REFERENCE = re.compile(r"`\{python\}\s*([^`]*)`")
DOTTED_NAME = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*\Z")


def resolve_text(text: str, namespace: dict) -> str:
    """Return ``text`` with each inline reference replaced by its value."""

    def value(match: re.Match) -> str:
        name = match.group(1).strip()
        if not DOTTED_NAME.match(name):
            raise ValueError(f"Quiz reference must be a plain Class.value_str name, got {name!r}")
        first, *rest = name.split(".")
        if first not in namespace:
            raise NameError(f"Quiz reference {name!r}: {first!r} is not defined in the chapter")
        result = namespace[first]
        for part in rest:
            result = getattr(result, part)
        if not isinstance(result, str):
            raise TypeError(f"Quiz reference {name!r} is a {type(result).__name__}; use a formatted _str or _math value")
        return str(result)

    resolved = REFERENCE.sub(value, text)
    if "{python}" in resolved:
        raise ValueError(f"Malformed quiz reference in {text!r}")
    return resolved


def resolve(node, namespace: dict):
    """Resolve every string in a parsed quiz file."""
    if isinstance(node, str):
        return resolve_text(node, namespace)
    if isinstance(node, list):
        return [resolve(item, namespace) for item in node]
    if isinstance(node, dict):
        return {key: resolve(item, namespace) for key, item in node.items()}
    return node


def emit_quiz(path: str | Path, namespace: dict) -> None:
    """Print the resolved quiz as a block that only the HTML book keeps.

    ``path`` is relative to ``books/``, so the cell runs from any folder.
    """
    quiz = resolve(json.loads((BOOKS / path).read_text(encoding="utf-8")), namespace)
    print('\n:::: {.content-visible when-format="html:js"}\n::: {.quiz-data}\n')
    # One line of ASCII JSON, so no quiz text can close the fence early.
    print("~~~~~~~~\n" + json.dumps(quiz) + "\n~~~~~~~~\n\n:::\n::::\n")
