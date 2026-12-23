"""Split LaTeX into tokens and read its groups."""

from __future__ import annotations

import re

# An inline `{python} ...` value is one token, because Quarto replaces it with a
# number before LaTeX sees the math. Its letters are not symbols.
_TOKEN = re.compile(r"`\{python\}[^`]*`|\\[A-Za-z]+|\\.|[A-Za-z]|\d|\s+|.", re.DOTALL)


def tokenize(math: str) -> list[str]:
    """Return the tokens of a piece of math. Joined, they give the text back."""
    return _TOKEN.findall(math)


def without_space(tokens: list[str]) -> str:
    """Join tokens, leaving out white space."""
    return "".join(token for token in tokens if not token.isspace())


def skip_space(tokens: list[str], start: int) -> int:
    """Return the index of the first token from ``start`` that is not white space."""
    while start < len(tokens) and tokens[start].isspace():
        start += 1
    return start


def read_group(tokens: list[str], start: int) -> tuple[list[str], int]:
    """Return one argument, a ``{group}`` or a single token, and the index after it."""
    start = skip_space(tokens, start)
    if start >= len(tokens):
        return [], start
    if tokens[start] != "{":
        return [tokens[start]], start + 1
    depth = 0
    for i in range(start, len(tokens)):
        depth += {"{": 1, "}": -1}.get(tokens[i], 0)
        if depth == 0:
            return tokens[start + 1 : i], i + 1
    return tokens[start + 1 :], len(tokens)


def skip_option(tokens: list[str], start: int) -> int:
    """Return the index after an optional ``[argument]``."""
    i = skip_space(tokens, start)
    if i >= len(tokens) or tokens[i] != "[":
        return start
    while i < len(tokens) and tokens[i] != "]":
        i += 1
    return i + 1


def outer_scripts(latex: str) -> set[str]:
    """Return which of ``_`` and ``^`` the LaTeX of a symbol has outside any braces."""
    depth, marks = 0, set()
    for character in latex:
        depth += {"{": 1, "}": -1}.get(character, 0)
        if depth == 0 and character in "_^":
            marks.add(character)
    return marks


def normalized(latex: str) -> str:
    """Return LaTeX without spaces or braces around one character, for comparison."""
    latex = re.sub(r"\s+", "", latex)
    return re.sub(r"([_^])\{(\\[A-Za-z]+|[^{}\\])\}", r"\1\2", latex)
