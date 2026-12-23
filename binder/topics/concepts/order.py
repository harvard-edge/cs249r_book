"""A chapter uses a concept only after the chapter that owns it.

Bad, in the map of ``03_ml_lifecycle``:

    touches:
      - {concept: Roofline model, owner: 11_hw_acceleration}

Either declare a preview, which tells the reader that the concept comes later, or move the
passage. This is a list of places to consider, so the check runs only when asked for.
"""

from __future__ import annotations

from typing import Iterator, Sequence

from binder.cli.core.concept_maps import chapter_number, read_concept_map
from binder.topics.check import Check, Finding, Page


def find_in_volume(pages: Sequence[Page], volume: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report touches of concepts that a later chapter owns."""
    root = pages[0].root
    for folder in sorted({page.file.parent for page in pages}):
        for path in sorted(folder.glob("*_concepts.y*ml")):
            found = read_concept_map(path)
            page = Page(path.relative_to(root).as_posix(), found.text, path)
            for mention in found.mentions():
                later = chapter_number(mention.owner) > chapter_number(found.chapter)
                if found.is_contract and mention.kind == "touches" and later:
                    message = (
                        f"touches: {mention.concept!r} is owned by later chapter "
                        f"{mention.owner}; used before it is taught"
                    )
                    yield (
                        page,
                        Finding(
                            line=found.line_of(mention.concept),
                            code="concept_map_wiring",
                            message=message,
                            suggestion="Declare a preview, or move the passage",
                            severity="warning",
                        ),
                    )


CHECK = Check(
    group="structure",
    name="concept-order",
    report_name="concept-order",
    description="Concepts used before their owning chapter",
    find_in_volume=find_in_volume,
    note="concepts used before their owning chapter (schema v2 maps)",
    default=False,
)
