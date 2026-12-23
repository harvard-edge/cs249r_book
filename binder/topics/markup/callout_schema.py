"""Callouts of one type share the same bold labels, in the same order.

Bad: a war story that goes from **Context** straight to **Fix**.
Good: **Context**, **Mechanism**, **Impact**, **Fix**, **Systems lesson**.

Examples and perspectives take many shapes, so they are not checked.
"""

from __future__ import annotations

import re
from typing import Iterator, Optional

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.markup.markdown import parse_div_opening

_TERM = "«term»"  # stands for a ***Term*** at the start of a line
_OLDER_STORIES = (  # still valid, so callouts written before the five-part form pass
    ("Context", "Failure mode", "Systems lesson"),
    ("Context", "Failure mode", "Consequence", "Systems lesson"),
    ("Context", "Failure mode", "Resolution", "Systems lesson"),
)
_LABELS = {
    "callout-case-study": _OLDER_STORIES,
    "callout-war-story": (
        ("Context", "Mechanism", "Impact", "Fix", "Systems lesson"),
        ("Context", "Mechanism", "Impact", "Response", "Systems lesson"),
        *_OLDER_STORIES,
    ),
    "callout-definition": ((_TERM,),),
}
_LABEL = re.compile(r"^\*\*([^*]+?)\*\*:")
_BOLD_ITALIC = re.compile(r"^\*\*\*([^*]+?)\*\*\*")
_CLOSING = re.compile(r"^:{3,}$")
_ID = re.compile(r"#([\w-]+)")


def find(page: Page) -> Iterator[Finding]:
    """Report each callout whose labels do not match its type."""
    open_divs: list[tuple[int, int, str, str, list[str]]] = []  # line, colons, type, id, labels
    for number, line in lines_outside_code(page.lines):
        text = line.strip()
        div = parse_div_opening(text)
        if div:
            name = _ID.search(div.attributes)
            kind = div.callouts[0] if div.callouts else ""
            open_divs.append((number, div.colons, kind, name[1] if name else "(no-id)", []))
        elif _CLOSING.match(text):
            for index in reversed(range(len(open_divs))):
                if open_divs[index][1] == len(text):
                    opened, _, kind, name, labels = open_divs.pop(index)
                    message = _mismatch(kind, name, labels)
                    if message:
                        yield Finding(
                            opened,
                            "callout_schema_mismatch",
                            message,
                            suggestion=f"Fold or rename labels so every .{kind} "
                            "shares the same structure",
                        )
                    break
        elif open_divs:
            label = _LABEL.match(text)
            if label:
                open_divs[-1][-1].append(label[1])
            elif _BOLD_ITALIC.match(text):
                open_divs[-1][-1].append(_TERM)


def _mismatch(kind: str, name: str, labels: list[str]) -> Optional[str]:
    """Return a message when the labels are not a form this type allows."""
    allowed = _LABELS.get(kind)
    if allowed is None or tuple(labels) in allowed:
        return None
    expected = " or ".join(f"[{' / '.join(form)}]" for form in allowed)
    found = " / ".join(labels) or "(none)"
    return f".{kind} {name}: expected bold labels {expected}; found [{found}]"


CHECK = Check(
    group="markup",
    name="callout-schema",
    report_name="callout-schema",
    description="Per-type bold-label structure (war-story, definition)",
    find=find,
    note="per-type bold-label structure "
    "(war-story = Context/Mechanism/Impact/Fix/Systems lesson)",
    default=False,
)
