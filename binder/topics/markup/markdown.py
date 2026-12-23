"""Callout parsing shared by the checks in this topic."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_OPENING = re.compile(r"^:{3,}\s*\{([^}]*)\}")
_CLASS = re.compile(r"\.([A-Za-z0-9_-]+)")

# The quoted title of a callout: ``title="Memory wall"``.
TITLE = re.compile(r"""title=["'](.*?)["']""")


@dataclass(frozen=True)
class DivOpening:
    """The first line of a fenced div, such as ``::: {.callout-tip title="..."}``."""

    attributes: str
    callouts: tuple[str, ...]  # its ``callout-*`` classes
    colons: int


def parse_div_opening(line: str) -> Optional[DivOpening]:
    """Return the div that a stripped line opens, if it opens one with ``{...}``."""
    match = _OPENING.match(line)
    if not match:
        return None
    callouts = tuple(name for name in _CLASS.findall(match[1]) if name.startswith("callout-"))
    return DivOpening(match[1], callouts, len(line) - len(line.lstrip(":")))
