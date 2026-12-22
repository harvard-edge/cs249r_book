"""Every label is cited, and every reference has a label.

Bad: ``@fig-scalling`` when the figure is ``{#fig-scaling}``: the reference prints as an
error, and no text cites the figure. Sections need no citation.
"""

from __future__ import annotations

import re
from typing import Collection, Iterator, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.refs.labels import DEFINITION, KINDS, REFERENCE, kind, with_options

_ALGORITHM_LABEL = re.compile(r"^#\|\s*label:\s*(algo?-[\w-]+)")  # in a pseudocode block


def find_across(
    pages: Sequence[Page], kinds: Collection[str] = tuple(KINDS.values())
) -> Iterator[tuple[Page, Finding]]:
    """Report labels that no page cites, and references to labels that no page defines."""
    defined: dict[str, tuple[Page, int]] = {}
    cited: dict[str, list[tuple[Page, int]]] = {}
    for page in pages:
        for number, line, in_code in _lines(page):
            if in_code:
                algorithm = _ALGORITHM_LABEL.match(line.lstrip())
                labels, references = [algorithm[1]] if algorithm else [], []
            else:
                labels, references = DEFINITION.findall(line), REFERENCE.findall(line)
            for label in labels:
                defined.setdefault(label, (page, number))
            for label in references:
                cited.setdefault(label[0].lower() + label[1:], []).append((page, number))
    for label, (page, number) in defined.items():
        if label not in cited and kind(label) in kinds and kind(label) != "Section":
            message = f"{kind(label)} label {label} is never referenced"
            yield page, Finding(number, "unreferenced_label", message, label, severity="warning")
    for label, places in cited.items():
        if label not in defined and kind(label) in kinds:
            message = f"Reference @{label} has no matching label definition"
            for page, number in places:
                yield page, Finding(number, "unresolved_reference", message, f"@{label}")


def _lines(page: Page) -> Iterator[tuple[int, str, bool]]:
    """Yield each line outside HTML comments, and whether it is in a code block.

    ``lines_outside_code`` does not fit: a comment may hold half of a code block.
    """
    in_code = in_comment = False
    for number, line in enumerate(page.lines, 1):
        if in_comment:
            in_comment = "-->" not in line
        elif not in_code and "<!--" in line and "-->" not in line[line.index("<!--") :]:
            in_comment = True
        elif line.lstrip().startswith("```"):
            in_code = not in_code
        else:
            yield number, line, in_code


CHECK = Check(
    group="labels",
    name="orphans",
    report_name="unreferenced-labels",
    description="Detect unreferenced labels and unresolved references",
    find_across=find_across,
    note="every label is cited and every reference has a label",
    with_options=lambda options: with_options(CHECK, options),
)
