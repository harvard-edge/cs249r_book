"""A section does not send readers to itself or to the section that contains it.

Bad: ``See @sec-caching`` inside the caching section. A section may point to its own
subsections.
"""

from __future__ import annotations

import re
from typing import Iterator, NamedTuple, Optional

from binder.topics.check import Check, Finding, Page

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+\{#([^}]+)\})?$")
_REFERENCE = re.compile(r"@(sec-[a-zA-Z0-9-]+)")


class _Section(NamedTuple):
    title: str
    label: Optional[str]


def find(page: Page) -> Iterator[Finding]:
    """Report each reference to the current section or its parent."""
    path: dict[int, _Section] = {}  # the open sections, by heading level
    titles = {m[3]: m[2].strip() for m in map(_HEADING.match, page.lines) if m and m[3]}
    for number, line in enumerate(page.lines, 1):
        if heading := _HEADING.match(line):
            level = len(heading[1])
            path = {key: value for key, value in path.items() if key < level}
            path[level] = _Section(heading[2].strip(), heading[3])
        if not path:
            continue
        *above, section = (path[level] for level in sorted(path))
        parent = above[-1].label if above else None
        if not section.label:
            continue
        for label in _REFERENCE.findall(line):
            if label == section.label:
                code, target = "self_reference", "itself"
            elif label == parent:
                code, target = "parent_reference", f"its parent '{titles[label]}'"
            else:
                continue
            yield Finding(
                line=number,
                code=code,
                message=f"Section '{section.title}' references {target} (@{label})",
                context=line.strip()[:120],
                severity="warning",
            )


CHECK = Check(
    group="refs",
    name="self-ref",
    report_name="self-referential",
    description="Detect self-references and references to a parent section",
    find=find,
    note="no section cites itself or its parent",
    default=False,
)
