"""Run aspell, the spelling checker behind ``check spelling``."""

from __future__ import annotations

import subprocess
from typing import AbstractSet, Sequence

_BREAK = "zqxjkbreak"  # not a word, so aspell prints it back between two texts


def misspelled(texts: Sequence[str], allowed: AbstractSet[str]) -> list[list[str]]:
    """Return the misspelled words in each text. ``allowed`` holds lowercase words."""
    if not texts:
        return []
    lines = [" ".join(text.split()) for text in texts]
    output = subprocess.run(
        ["aspell", "list", "--lang=en"],
        input=f"\n{_BREAK}\n".join(lines),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found: list[list[str]] = [[]]
    for word in output.split():
        if word == _BREAK:
            found.append([])
        elif word.lower() not in allowed:
            found[-1].append(word)
    return found
