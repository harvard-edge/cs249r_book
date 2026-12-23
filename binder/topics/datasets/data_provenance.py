"""Every dataset says where its numbers came from, and matches its sealed record.

Bad: a ``latency.csv`` that starts with ``step,latency_ms``. Good::

    # Figures: vol1:fig-demo-curve
    # Source: Demo et al. (2025), Benchmarking Systems (@demo2025paper)
    # Locator: Table 2, p. 4
    ...
    step,latency_ms

``books/DATA_PROVENANCE.md`` describes the whole header and how to seal a dataset. A chapter
must read its data with ``load_series("...")`` so that this check can see which files it uses.
"""

from __future__ import annotations

from functools import cache
from itertools import chain
from typing import Iterator, Optional, Sequence

from binder.topics.check import Check, Finding, Page
from binder.topics.datasets.chapters import chapter_problems, loaded_dataset, uses
from binder.topics.datasets.citations import Bibliography, citation_problems
from binder.topics.datasets.columns import column_problems
from binder.topics.datasets.files import (
    SUFFIXES,
    Dataset,
    is_dataset,
    is_stray,
    source_pages,
)
from binder.topics.datasets.header import header_problems
from binder.topics.datasets.links import labels, link_problems
from binder.topics.datasets.manifest import manifest_problems


def find_unsealed(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report every problem except differences from the sealed record."""
    pages = source_pages(pages)
    for page in pages:
        if is_stray(page.path):
            yield page, _misplaced(page)
        elif page.path.endswith(".qmd"):
            for found in chapter_problems(_with_text(page)):
                yield page, found
    given = _datasets(pages)
    if not given:
        return
    bibliography = Bibliography.beside(given[0].page)
    labels_in = cache(labels)  # many datasets name figures in the same volume
    for dataset in given:
        problems = chain(
            header_problems(dataset),
            column_problems(dataset),
            citation_problems(dataset, bibliography),
            link_problems(dataset, labels_in),
        )
        for found in problems:
            yield dataset.page, found


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report every problem with the given datasets and with those the given chapters read."""
    yield from find_unsealed(pages)
    pages = source_pages(pages)
    if given := _datasets(pages):
        whole_book = any(is_dataset(page.path) for page in pages)
        yield from manifest_problems(pages[0].root, given, whole_book=whole_book)


def _datasets(pages: Sequence[Page]) -> list[Dataset]:
    """Return the datasets among the pages, then the others that the chapters read."""
    found = {page.path: Dataset(page) for page in pages if is_dataset(page.path)}
    for page in pages:
        if page.path.endswith(".qmd"):
            for use in uses(_with_text(page)):
                dataset: Optional[Dataset] = loaded_dataset(page, use.path)
                if dataset and is_dataset(dataset.page.path):
                    found.setdefault(dataset.page.path, dataset)
    return list(found.values())


def _with_text(page: Page) -> Page:
    """Read a chapter. The check is ``binary`` because some misplaced files are not text."""
    return Page(page.path, page.file.read_text(encoding="utf-8", errors="replace"), page.file)


def _misplaced(page: Page) -> Finding:
    return Finding(
        line=1,
        code="stray_chapter_dataset",
        message=f"{page.file.name} is data, but is not a CSV file in a chapter's data/ folder.",
        context=page.path,
    )


CHECK = Check(
    group="figures",
    name="data-provenance",
    report_name="figure-data-provenance",
    description="Every dataset states its source and matches its sealed record",
    find_across=find_across,
    note="every data/*.csv states its source and matches its sealed record",
    guide="books/DATA_PROVENANCE.md",
    suffix=(".qmd", *SUFFIXES),
    binary=True,
)
