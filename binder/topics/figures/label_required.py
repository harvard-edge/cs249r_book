"""Every image in body text belongs to a numbered figure.

Bad: ``![](images/svg/scaling.svg)`` alone in the text, where prose cannot cite it.
Good: the same line inside ``::: {#fig-scaling ...}``.

Images in callouts and margin columns, and chapter covers, need no label.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.captions import UNCAPTIONED_PAGES
from binder.topics.check import Check, Finding, Page

_IMAGE = re.compile(r"!\[[^\]]*\]\s*\([^)]+\)")
_LABELED_IMAGE = re.compile(r"!\[[^\]]*\]\s*\([^)]+\)\s*\{[^}]*#fig-")
_COVER = re.compile(r"!\[[^\]]*\]\s*\([^)]*/cover_[\w-]+\.(png|jpg|jpeg|svg|gif|webp)")
_OPENING = re.compile(r"^:::+\s*\{")
_CLOSING = re.compile(r"^:::\s*$")
_EXEMPT_OPENING = re.compile(r"^:::+\s*\{([^}]*\.callout-|[^}]*#fig-[\w-]|.*\.column-margin)")


def find(page: Page) -> Iterator[Finding]:
    """Report each image that has no label and is in no div that excuses it."""
    exempt: list[bool] = []  # for each open div, whether images in it need no label
    in_code = False
    for number, line in enumerate(page.lines, 1):
        if line.startswith("```"):
            in_code = not in_code
        elif in_code:
            continue
        elif _OPENING.match(line):
            exempt.append(_EXEMPT_OPENING.match(line) is not None)
        elif _CLOSING.match(line):
            if exempt:
                exempt.pop()
        elif (
            _IMAGE.search(line)
            and not any(exempt)
            and not _LABELED_IMAGE.search(line)
            and not _COVER.search(line)
        ):
            yield Finding(
                line=number,
                code="figure_missing_label",
                message=(
                    "Markdown image figure has no {#fig-X} label and is not enclosed in a "
                    "`::: {#fig-X ...}` div. Wrap it so the figure can be cross-referenced "
                    "with `@fig-X` in prose."
                ),
                context=line.strip()[:120],
            )


CHECK = Check(
    group="figures",
    name="label-required",
    report_name="figure-label-required",
    description=(
        "Markdown-image figures in body prose must carry a "
        "{#fig-X} label so they can be cross-referenced"
    ),
    find=find,
    note="![](...) markdown images in body prose need {#fig-X}",
    skip=UNCAPTIONED_PAGES,
    baseline="figure_label_required",
)
