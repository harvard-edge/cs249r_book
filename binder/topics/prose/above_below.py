"""Point to a section or figure, not to "above" or "below".

Bad: ``As shown above, memory binds first.``

Good: ``As @fig-roofline shows, memory binds first.``

Layout moves figures, so "above" can be wrong in print.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import excerpt

_PLACE = re.compile(
    r"\b(?:as shown|see|discussed|mentioned|described|noted|outlined|listed) (?:above|below)\b",
    re.IGNORECASE,
)


def find(page: Page) -> Iterator[Finding]:
    """Report each phrase that points up or down the page, outside headings."""
    for number, line in lines_outside_code(page.lines):
        if line.lstrip().startswith("#"):
            continue
        for match in _PLACE.finditer(line):
            yield Finding(
                number,
                "mitpress_above_below",
                'Use @sec-/@fig- cross-refs or "earlier"/"later", not "above"/"below"',
                context=excerpt(line, *match.span()),
                suggestion="Replace spatial phrase with a section cross-reference (@sec-...) "
                "or temporal word ('earlier' / 'later')",
                severity="warning",
            )


CHECK = Check(
    group="prose",
    name="above-below",
    report_name="mitpress-above-below",
    description='No "above"/"below" spatial refs — use cross-refs or "earlier"/"later"',
    find=find,
    note='no "above"/"below" spatial refs',
)
