"""Read a built PDF: its text, and which volume it is."""

from __future__ import annotations

import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

import yaml

from binder.topics.check import Finding

BOOKS = Path(__file__).resolve().parents[3] / "books"
_NOT_CHAPTERS = {"frontmatter", "backmatter", "parts", "shared"}


def text_of(pdf: Path, *, layout: bool = True) -> str:
    """Return a PDF's text, with a form feed after each page.

    With *layout*, text stays in the columns where it is printed.
    """
    return _text(pdf, layout, pdf.stat().st_mtime_ns)


@lru_cache(maxsize=8)
def _text(pdf: Path, layout: bool, _changed: int) -> str:
    command = ["pdftotext", *(["-layout"] if layout else []), str(pdf), "-"]
    run = subprocess.run(command, capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"pdftotext failed on {pdf}: {(run.stderr or run.stdout).strip()}")
    return run.stdout


def volume_of(pdf: Path) -> Optional[str]:
    """Return ``vol1`` for a PDF of Volume I, or None if its name does not say."""
    found = re.search(r"Vol(?:ume)?[-_ ]?(\d)", pdf.name, re.I)
    return f"vol{found[1]}" if found else None


def chapters(volume: str, books: Path = BOOKS) -> list[Path]:
    """Return the files of a volume's numbered chapters, in printed order."""
    config = books / "config" / f"_quarto-pdf-{volume}.yml"
    book = yaml.safe_load(config.read_text(encoding="utf-8")).get("book", {})

    def files(entries: list) -> Iterator[str]:
        for entry in entries:
            if isinstance(entry, str):
                yield entry
            elif isinstance(entry, dict):
                if entry.get("file"):
                    yield entry["file"]
                yield from files(entry.get("chapters", []))

    names = [Path(name) for name in dict.fromkeys(files(book.get("chapters", [])))]
    return [
        books / name
        for name in names
        if name.parts[0] == volume
        and not _NOT_CHAPTERS.intersection(name.parts)
        and name.stem not in {"index", "references"}
    ]


def counted(code: str, message: str, count: int, severity: str = "error") -> Finding:
    """Return a finding that stands for *count* places in a PDF."""
    context = f"{count} occurrences" if count > 1 else ""
    return Finding(1, code, message, context, severity=severity)


def missing_package(name: str) -> Finding:
    """Return the finding for a check whose Python package is not installed."""
    message = f"{name} is not installed, so this check could not run"
    suggestion = f"pip install {name} for the Python that runs binder"
    return Finding(1, f"{name.lower()}_missing", message, suggestion=suggestion)
