"""The figures a dataset says it feeds, and the script it says made it."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Iterator, Optional

from binder.cli.core.qmd import iter_qmd_files
from binder.topics.check import Finding
from binder.topics.datasets.files import Dataset, repo_root, targets

ANCHOR = re.compile(r"\{#((?:fig|tbl|sec)-[A-Za-z0-9_-]+)")

_IN_BOOK = re.compile(r"(vol\d+):((?:fig|tbl|sec)-[A-Za-z0-9_-]+)")
_ELSEWHERE = re.compile(r"auxiliary\s*\(\s*([^()\s]+)\s*\)")
_USERS = re.compile(r"(?:mlsysim|slides|binder|labs|shared)/.+\.(?:py|qmd|sh)")
_SCRIPT = re.compile(r"(?:binder|shared|mlsysim|books|slides|scripts)/\S+\.(?:py|sh|R)\b")
# Headers are part of the sealed file, so a script that moves keeps its old name there.
_MOVED = {
    "binder/tools/scripts/extract_epoch_sustainability_data.py": (
        "books/shared/scripts/extract_epoch_sustainability_data.py"
    ),
}


def labels(volume: Path) -> set[str]:
    """Return the figure, table, and section labels defined in a volume."""
    pages = (file.read_text(encoding="utf-8", errors="replace") for file in iter_qmd_files(volume))
    return {label for text in pages for label in ANCHOR.findall(text)}


def link_problems(
    dataset: Dataset, labels_in: Callable[[Path], set[str]] = labels
) -> Iterator[Finding]:
    """Report figures that do not exist, and files that never mention the dataset."""
    for target in targets(dataset):
        if problem := _target_problem(dataset, target, labels_in):
            yield _finding(dataset, "Figures", "series_unresolved_figure_target", problem)
    for script in _SCRIPT.findall(dataset.field("Generator")):
        if problem := _mention_problem(dataset, _MOVED.get(script, script)):
            yield _finding(dataset, "Generator", "series_missing_generator_script", problem)


def _target_problem(
    dataset: Dataset, target: str, labels_in: Callable[[Path], set[str]]
) -> Optional[str]:
    """Return what is wrong with one entry of ``# Figures:``."""
    if elsewhere := _ELSEWHERE.fullmatch(target):
        path = elsewhere.group(1)
        if not _USERS.fullmatch(path):
            return f"is for {path}, which is not a script or page that could use it."
        return _mention_problem(dataset, path)
    if not (in_book := _IN_BOOK.fullmatch(target)):
        return f"is for {target!r}, not 'volN:fig-name' or 'auxiliary (path)'."
    volume, label = in_book.groups()
    if label not in labels_in(dataset.page.root / volume):
        return f"is for {target}, which is not in books/{volume}."
    return None


def _mention_problem(dataset: Dataset, path: str) -> Optional[str]:
    """Return what is wrong if a file is missing or does not name the dataset."""
    file = repo_root(dataset.page) / path
    if not file.is_file():
        return f"names {path}, which does not exist."
    if dataset.name not in file.read_text(encoding="utf-8", errors="replace"):
        return f"names {path}, which never mentions it."
    return None


def _finding(dataset: Dataset, key: str, code: str, message: str) -> Finding:
    return Finding(
        line=dataset.line_of(key),
        code=code,
        message=f"{dataset.name} {message}",
        context=f"# {key}: {dataset.field(key)}"[:140],
    )
