"""Every "see" and "see also" entry points to a term the volume's index has.

Bad: ``\\index{GPU|see{Accelerators}}`` when the volume only indexes
``Accelerator``. The reader looks up a term that is not there.
"""

from __future__ import annotations

from typing import Iterator, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.index.markdown import SEE_ENTRY, UNINDEXED_PAGES, headword, tags


def find_in_volume(pages: Sequence[Page], volume: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each entry on ``pages`` whose target no page of ``volume`` indexes."""
    indexed = {headword(key) for page in volume for _, key in tags(page) if not SEE_ENTRY.match(key)}
    for page in pages:
        for number, key in tags(page):
            entry = SEE_ENTRY.match(key)
            if entry and entry[2].strip() not in indexed:
                yield page, Finding(
                    line=number,
                    code="xref_unresolved",
                    message=f"'{entry[1].strip()}' -> '{entry[2].strip()}' (target not found)",
                )


CHECK = Check(
    group="index",
    name="xref-resolves",
    report_name="index-xref-resolves",
    description="\\index{} see/seealso target resolution",
    find_in_volume=find_in_volume,
    note="every |see / |seealso target resolves to a real main entry",
    skip=UNINDEXED_PAGES,
)
