"""Where the book's datasets are, and how to read one."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from binder.cli.core.qmd import is_generated
from binder.cli.core.rule_files import rule_data
from binder.topics.check import Page

RULES_FILE = "prose_rules.yaml"
SUFFIXES = (".csv", ".tsv", ".parquet", ".feather", ".npy", ".npz", ".pkl", ".xlsx")

_IN_A_VOLUME = re.compile(r"vol\d+/")
_DEFAULT_PLACEHOLDERS = ("TODO", "TBD", "FIXME", "XXX", "PLACEHOLDER", r"LOREM\s+IPSUM")
_DEFAULT_EMPTY = frozenset({"n/a", "na", "none", "unknown", "null"})
_DEFAULT_REASSURANCE = ("genuine", "strictly", "label-blind", r"zero\s+blending", "clean-room")
_DEFAULT_REAL_HYPHENS = ("time", "world", "valued", "life", "estate", "number")


def _provenance_patterns() -> tuple[frozenset[str], re.Pattern[str], re.Pattern[str]]:
    sec = rule_data(RULES_FILE).get("dataset_provenance")
    sec = sec if isinstance(sec, dict) else {}
    empty = frozenset(str(x).lower() for x in (sec.get("empty_answers") or _DEFAULT_EMPTY))
    ph = [str(x) for x in (sec.get("placeholders") or _DEFAULT_PLACEHOLDERS)]
    reassure = [str(x) for x in (sec.get("banned_reassurance_words") or _DEFAULT_REASSURANCE)]
    real_exc = [str(x) for x in (sec.get("real_hyphen_exceptions") or _DEFAULT_REAL_HYPHENS)]
    ph_re = re.compile(r"\b(?:" + "|".join(ph) + r")\b", re.IGNORECASE)
    re_re = re.compile(
        r"\b(?:" + "|".join(reassure) + r")\b|100%|\breal(?!-(?:" + "|".join(real_exc) + r"))\b",
        re.IGNORECASE,
    )
    return empty, ph_re, re_re


@dataclass(frozen=True)
class Dataset:
    """One CSV file: ``# Key: value`` lines, a row of column names, and rows of data."""

    page: Page

    @cached_property
    def series(self) -> Any:
        """The file as chapters see it, through ``mlsysim``'s ``load_series``."""
        folder = str(Path(__file__).resolve().parents[3] / "mlsysim")
        if folder not in sys.path:
            sys.path.insert(0, folder)
        from mlsysim.core.series_loader import load_series  # slow to import

        return load_series(self.page.file)

    @property
    def name(self) -> str:
        """The file's name without its folder."""
        return self.page.file.name

    @property
    def notes(self) -> tuple[str, ...]:
        """The lines above the column names, which all start with ``#``."""
        return self.series.provenance_comments

    def field(self, key: str) -> str:
        """Return the value of ``# Key:``, or an empty string."""
        return self.series.provenance.get(key.lower().replace("-", "_"), "").strip()

    def line_of(self, key: str) -> int:
        """Return the line that ``# Key:`` is on, or 1."""
        return self._find(rf"#\s?{re.escape(key)}\s*:")

    def line_of_column(self, name: str) -> int:
        """Return the line that describes a column, or 1."""
        return self._find(rf"#\s{{2,}}{re.escape(name)}\s*:")

    def _find(self, pattern: str) -> int:
        found = (i for i, line in enumerate(self.notes, 1) if re.match(pattern, line, re.I))
        return next(found, 1)


def repo_root(page: Page) -> Path:
    """Return the repository's folder, which contains ``books/``."""
    return page.root.parent


def is_dataset(path: str) -> bool:
    """Return True for a CSV file in a chapter's ``data/`` folder."""
    folders = Path(path).parts[:-1]
    return bool(_IN_A_VOLUME.match(path)) and path.endswith(".csv") and "data" in folders


def is_stray(path: str) -> bool:
    """Return True for a file of data that is in a volume but not where datasets belong."""
    return bool(_IN_A_VOLUME.match(path)) and path.endswith(SUFFIXES) and not is_dataset(path)


def source_pages(pages: Sequence[Page]) -> list[Page]:
    """Return the pages that people wrote, leaving out what a build made."""
    return [page for page in pages if not is_generated(page.file, page.root)]


def datasets(books: Path) -> Iterator[Dataset]:
    """Yield every dataset in the book, in order of path."""
    for file in sorted(books.rglob("data/*.csv")):
        path = file.relative_to(books).as_posix()
        if is_dataset(path) and not is_generated(file, books):
            yield Dataset(Page(path, "", file))


def targets(dataset: Dataset) -> list[str]:
    """Return what ``# Figures:`` lists, such as ``vol1:fig-ds-time``."""
    return [part.strip() for part in dataset.field("Figures").split(",") if part.strip()]


def placeholder(text: str) -> Optional[str]:
    """Return the word that shows a value was never filled in, such as ``TODO``."""
    empty, ph_re, _ = _provenance_patterns()
    if text.strip().lower() in empty:
        return text.strip()
    found = ph_re.search(text)
    return found.group() if found else None


def reassurance(text: str) -> Optional[str]:
    """Return a word that vouches for a number without saying how it was obtained."""
    _, _, re_re = _provenance_patterns()
    found = re_re.search(text)
    return found.group() if found else None


def word_count(text: str) -> int:
    """Count words, treating ``latency_ms`` as one."""
    return len(re.findall(r"[A-Za-z0-9_]+", text))
