"""A citation is not followed by its year, which it already prints.

Bad: ``[@moore1965] (1965)``. Good: ``[@moore1965]``.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.refs.markdown import around, without_code_spans

# Years from 1800 on, so that "(1964 ms)" does not match.
_YEAR_AFTER_CITATION = re.compile(r"\[-?@[^\]]+\]\s*\((1[89]\d{2}|20\d{2})\)")


def find(page: Page) -> Iterator[Finding]:
    """Report each year in parentheses right after a citation."""
    for number, line in lines_outside_code(page.lines):
        text = without_code_spans(line)
        for match in _YEAR_AFTER_CITATION.finditer(text):
            yield Finding(
                line=number,
                code="duplicate_citation_year",
                message=(
                    "Redundant (YEAR) after citation — Pandoc already renders the year "
                    "inside the citation. Move citation to sentence end or reword to avoid "
                    "two parenthetical years."
                ),
                context=around(text, match, 10, 10),
            )


CHECK = Check(
    group="refs",
    name="duplicate-year",
    report_name="duplicate-citation-year",
    description='Flag "[@citekey] (YEAR)" — citation already carries the year',
    find=find,
    note='"[@foo1964] (1964)" — redundant year after citation',
)
