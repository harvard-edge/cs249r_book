"""One term does not have both page numbers and a "see" entry on the same page.

Bad::

    \\index{GPU} ... \\index{GPU|see{Accelerator}}

MakeIndex stops with an error on that pair. Good: keep one of the two.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page
from binder.topics.index.markdown import INDEX_TAG, SEE_ENTRY, UNINDEXED_PAGES, headword


def find(page: Page) -> Iterator[Finding]:
    """Report each term that has both kinds of entry."""
    direct: dict[str, int] = {}
    see: dict[str, int] = {}
    for number, line in enumerate(page.lines, 1):
        for match in INDEX_TAG.finditer(line):
            entry = SEE_ENTRY.match(match[1])
            if entry:
                see[entry[1].strip()] = number
            else:
                direct[headword(match[1])] = number
    for term in sorted(direct.keys() & see.keys()):
        yield Finding(
            line=see[term],
            code="makeindex_encap_conflict",
            message=(
                f"Term '{term}' has direct \\index on line {direct[term]} and '|see' index "
                f"on line {see[term]} (causes makeindex error)"
            ),
        )


CHECK = Check(
    group="index",
    name="encap-conflicts",
    report_name="index-encap-conflicts",
    description="\\index{} makeindex encap conflict check",
    find=find,
    note="no direct \\index{X} and \\index{X|see{Y}} on same term",
    skip=UNINDEXED_PAGES,
)
