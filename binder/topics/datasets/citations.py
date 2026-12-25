"""The works that a dataset cites."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from binder.cli.core.bib_parser import parse_bib, verify_entry_against_manifest
from binder.cli.core.callout_blocks import numbered_prefixes
from binder.cli.core.citations import NON_CITATION_PREFIXES
from binder.cli.core.project_config import resolve_bib_path
from binder.topics.check import Finding, Page
from binder.topics.datasets.columns import rows
from binder.topics.datasets.files import Dataset, repo_root

CITING_FIELDS = ("Source", "Locator", "Computation", "Notes")
CITING_COLUMNS = {"source_key", "bib_key", "bibkey", "citekey", "citation_key"}

_CITATION = re.compile(r"(?<![A-Za-z0-9._+-])@([A-Za-z][A-Za-z0-9_:+.-]*[A-Za-z0-9])")


def _is_xref_label(key: str) -> bool:
    prefixes = NON_CITATION_PREFIXES + tuple(f"{p}-" for p in numbered_prefixes())
    return key.lower().startswith(prefixes)


@dataclass(frozen=True)
class Bibliography:
    """The shared bibliography, and the record of which entries were checked."""

    entries: dict[str, str]
    record: dict[str, Any]

    @classmethod
    def beside(cls, page: Page) -> Bibliography:
        """Read the bibliography of the repository that a page is in."""
        root = repo_root(page)
        text = resolve_bib_path("master", root).read_text(encoding="utf-8")
        record = resolve_bib_path("manifest", root).read_text(encoding="utf-8")
        return cls({entry.key: entry.raw for entry in parse_bib(text)[0]}, json.loads(record))

    def problem(self, key: str) -> Optional[tuple[str, str]]:
        """Return the code and message for a key that cannot be relied on."""
        if key not in self.entries:
            return "series_unresolved_citekey", f"cites @{key}, which is not in the bibliography."
        verified, _ = verify_entry_against_manifest(key, self.entries[key], self.record)
        if verified:
            return None
        return (
            "series_unverified_citekey",
            f"cites @{key}, whose entry was not checked or has changed since.",
        )


def citation_problems(dataset: Dataset, bibliography: Bibliography) -> Iterator[Finding]:
    """Report a dataset that cites nothing, and works that nobody has checked."""
    cited = list(_cited_in_header(dataset))
    if not cited:
        yield Finding(
            line=dataset.line_of("Source"),
            code="series_missing_citekey",
            message=f"{dataset.name} cites no work from the bibliography.",
            context=f"# Source: {dataset.field('Source')}"[:140],
        )
    seen = set()
    for line, key in [*cited, *_cited_in_rows(dataset)]:
        if key not in seen and (problem := bibliography.problem(key)):
            code, message = problem
            yield Finding(line=line, code=code, message=f"{dataset.name} {message}", context=key)
        seen.add(key)


def _cited_in_header(dataset: Dataset) -> Iterator[tuple[int, str]]:
    """Yield the line and key of each ``@key`` in the lines above the table."""
    for field in CITING_FIELDS:
        for key in _CITATION.findall(dataset.field(field)):
            if not _is_xref_label(key):
                yield dataset.line_of(field), key


def _cited_in_rows(dataset: Dataset) -> Iterator[tuple[int, str]]:
    """Yield the line and key of each citation in a column such as ``source_key``."""
    names, *table = rows(dataset) or [(0, [])]
    for index, name in enumerate(names[1]):
        if name in CITING_COLUMNS:
            for line, row in table:
                cell = row[index] if index < len(row) else ""
                for key in re.split(r"[;,]", cell):
                    if key.strip():
                        yield line, key.strip().lstrip("@")
