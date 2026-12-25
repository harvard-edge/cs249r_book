"""A callout title says what this callout is about.

Bad: ``title="Example"``, ``title="Memory binds first."``, ``title="See @sec-a"``.
Good: ``title="Memory binds first"``.

A title is plain text in HTML and EPUB, so a cross-reference in it is not resolved.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional, Sequence

from binder.cli.core.callout_blocks import BLOCKS_FILE
from binder.topics.check import Check, Finding, Page
from binder.topics.markup.markdown import TITLE

_FENCE = re.compile(r"^:{3,}\s*\{?(.*?)\}?\s*$")
_CLASS = re.compile(r"\.([a-zA-Z0-9_-]+)")
_SHORT_TYPES = frozenset(
    "dfn exmp nbk pri thm lem cor prop rem case lighthouse takeaway".split()
)
_UNTITLED_TYPES = ("callout-learning-objectives", "callout-takeaways")
_GENERIC = frozenset(
    "note tip important warning caution callout untitled title example definition".split()
)


def find(page: Page) -> Iterator[Finding]:
    """Report each callout whose title is missing, generic, or malformed."""
    for number, line in enumerate(page.lines, 1):
        text = line.strip()
        fence = _FENCE.match(text)
        kind = _callout_type(fence[1].strip()) if fence else None
        if not kind or kind in _UNTITLED_TYPES:
            continue
        quoted = TITLE.search(fence[1])
        title = quoted[1] if quoted else _title_in_body(page.lines[number : number + 5])
        problem = _problem(kind, title.strip())
        if problem:
            yield Finding(number, *problem, context=text[:100])


def _callout_type(attributes: str) -> Optional[str]:
    """Return the callout type among a fence's classes, if it has one."""
    classes = _CLASS.findall(attributes)
    if not classes and attributes and not attributes.startswith(("#", ".")):
        classes = attributes.split()[:1]
    names = (name.lower() for name in classes)
    return next((n for n in names if n.startswith("callout") or n in _SHORT_TYPES), None)


def _title_in_body(lines: Sequence[str]) -> str:
    """Return a title given as a heading or a short bold line at the top of the callout."""
    for line in map(str.strip, lines):
        if line.startswith("#"):
            return line.lstrip("#")
        if line.startswith("**") and line.endswith("**") and len(line) < 80:
            return line.strip("*")
    return ""


def _problem(kind: str, title: str) -> Optional[tuple[str, str]]:
    """Return the code and message for the first thing wrong with a title."""
    if not title:
        return (
            "callout_missing_title",
            f"Callout ':::.{kind}' is missing a descriptive title -- add title=\"...\"",
        )
    if title.lower() in _GENERIC:
        return (
            "callout_generic_title",
            f"Callout title '{title}' is generic -- use a specific descriptive title",
        )
    if title.endswith(".") and not title.endswith(("etc.", "e.g.", "p.")):
        return (
            "callout_title_trailing_period",
            f"Callout title '{title}' has trailing period -- "
            "remove trailing period per title style",
        )
    if "@" in title:
        return (
            "callout_title_xref_leak",
            f"Callout title attribute '{title}' contains '@' cross-reference -- "
            "remove @-ref from title attribute",
        )
    return None


CHECK = Check(
    group="markup",
    name="callout-title-hygiene",
    report_name="callout-title-hygiene",
    description="Flag callout blocks with generic, missing, or improperly formatted titles",
    find=find,
    note="callout title presence, generic titles, trailing periods, and @-ref leaks",
    rule_file=BLOCKS_FILE,
)
