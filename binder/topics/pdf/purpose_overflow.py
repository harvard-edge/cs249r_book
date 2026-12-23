"""The Purpose of a chapter fits on the page where the chapter starts.

That page has the title, the cover image, a question in italics, and one paragraph. If the
paragraph is two lines too long, those lines get a page of their own.

The check takes the question and the end of each paragraph from the source, and looks for
them in the PDF. If it cannot find them, it says so instead of passing, as the PDF may be
older than the source. Volume IV has no Purpose heading, only the question.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterator, Optional, Sequence

from binder.cli.core.discovery import ChapterDiscovery
from binder.cli.core.pdf import load_pdf_chapter_map
from binder.topics.check import Check, Finding, Page
from binder.topics.pdf.built import BOOKS, chapters, text_of, volume_of

_WEB_ONLY = re.compile(r'^:{3,}\s*\{\.content-visible (?:unless-format="pdf"|when-format="html)')
_QUESTION = re.compile(r"^([*_])([^\n]+)\1[ \t]*$", re.M)
_END = re.compile(
    r"^## +|\{\{<\s*pagebreak\s*>\}\}|\\(?:newpage|clearpage|cleardoublepage)\b|"
    r"^:{3,}.*\.callout-learning-objectives",
    re.M,
)
_NOT_PROSE = ("\\", ":", "![", "{{<", "#")


def words_of(text: str) -> str:
    """Return the words of source or printed text, in a form that is the same for both."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=\w)[-\u00ad\u2010\u2011]\s*(?=\w)", "", text)  # hyphens at line ends
    text = re.sub(r"`\{python\}[^`]*`", " ", text)
    text = re.sub(r"\\index\{[^}]*\}|\[\^[^]]+\]|\[@[^]]+\]", "", text)
    text = re.sub(r"@(?:sec|fig|tbl|eq)-[\w.-]+", " ", text)
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def _printed(text: str) -> str:
    """Return source text without the blocks that only the website shows."""
    kept = []
    depth = 0
    for line in text.splitlines(keepends=True):
        if depth:
            depth += 0 if not line.startswith(":::") else 1 if line.strip(":\n ") else -1
        elif _WEB_ONLY.match(line):
            depth = 1
        else:
            kept.append(line)
    return "".join(kept)


def opening(source: str) -> list[tuple[str, str]]:
    """Return the question and the paragraphs that a chapter starts with, as words.

    The list is empty if the chapter does not start with both.
    """
    heading = re.search(r"^## Purpose[^\n]*\n", source, re.M)
    text = _printed(source[heading.end() :] if heading else source)
    question = _QUESTION.search(text)
    end = _END.search(text, question.end() if question else 0)
    if not question or re.search(r"^## +", text[: question.start()], re.M):
        return []
    body = text[question.end() : end.start() if end else None]
    body = re.sub(r"<!--[\s\S]*?-->", "", body)
    body = re.sub(r"^(`{3,}|~{3,})[^\n]*\n[\s\S]*?^\1[^\n]*$", "", body, flags=re.M)
    lines = (line for line in body.splitlines() if not line.lstrip().startswith(_NOT_PROSE))
    paragraphs = [words_of(part) for part in re.split(r"\n\s*\n", "\n".join(lines))]
    named = [
        (f"paragraph {number}", words)
        for number, words in enumerate(paragraphs, 1)
        if len(words.split()) >= 4
    ]
    return [("hook", words_of(question[2])), *named] if named else []


def _sheet_with(pages: Sequence[str], sheets: range, words: str, *, start: bool) -> Optional[int]:
    """Return the first sheet that has the start, or the end, of some words.

    Fewer words are tried if many are not found, as a line may have been split by a figure.
    """
    parts = words.split()
    for count in (12, 10, 8, 6, 4):
        if len(parts) >= count:
            wanted = " ".join(parts[:count] if start else parts[-count:])
            for sheet in sheets:
                if wanted in pages[sheet - 1]:
                    return sheet
    return None


def _expected(volume: str, chapter: Optional[str], books: Path) -> list[Path]:
    """Return the files of the chapters to check: all of a volume's, or the one named."""
    expected = chapters(volume, books)
    if chapter:
        discovery = ChapterDiscovery(books)
        prefix, _ = discovery._parse_chapter_spec(chapter)
        if prefix and prefix != volume:
            raise ValueError(f"Chapter {chapter!r} is outside {volume}")
        name = chapter if prefix else f"{volume}/{chapter}"
        chosen = discovery.find_chapter_file(name, allow_fuzzy=True)
        if chosen not in expected:
            raise ValueError(f"Not a configured main chapter of {volume}: {chapter}")
        return [chosen]
    if not expected:
        raise ValueError(f"No main chapters configured for {volume}")
    return expected


def faults(
    pdf: Path, volume: str, *, chapter: Optional[str] = None, books: Path = BOOKS
) -> Iterator[Finding]:
    """Yield the chapters of a PDF whose opening is longer than its page."""
    try:
        expected = _expected(volume, chapter, books)
        pages = [words_of(page) for page in text_of(pdf, layout=False).split("\f")]
    except (OSError, RuntimeError, ValueError) as exc:
        yield Finding(1, "purpose-unverified", str(exc))
        return
    starts, _ = load_pdf_chapter_map(pdf)
    if not starts:
        message = "PDF chapter bookmarks could not be read; opener pages cannot be verified"
        yield Finding(1, "purpose-unverified", message)
        return
    titles = ChapterDiscovery(books)
    for file in expected:
        if not file.is_file():
            yield Finding(1, "purpose-source-missing", f"Source not found: {file}")
            continue
        title = words_of(titles._chapter_title(file))
        found = [
            sheet for sheet, name in starts if words_of(re.sub(r"^\d+[.\s]+", "", name)) == title
        ]
        if len(found) != 1:
            message = (
                f"{file.name}: expected one chapter bookmark for {title!r}, found {len(found)}"
            )
            yield Finding(1, "purpose-missing-chapter", message)
            continue
        first = found[0]
        last = min((sheet - 1 for sheet, _ in starts if sheet > first), default=len(pages))
        for code, message in _misplaced(file, pages, first, min(last, len(pages))):
            yield Finding(first, code, message)


def _misplaced(
    file: Path, pages: Sequence[str], first: int, last: int
) -> Iterator[tuple[str, str]]:
    """Yield what is wrong with the opening of one chapter, printed from sheet *first*."""
    parts = opening(file.read_text(encoding="utf-8"))
    if not parts:
        yield (
            "purpose-source-unrecognized",
            f"{file.name}: cannot identify opener hook and prose in source",
        )
    for name, words in parts:
        sheet = _sheet_with(pages, range(first, last + 1), words, start=name == "hook")
        if sheet is None:
            yield (
                "purpose-anchor-missing",
                f"{file.name}: {name} anchor not found in PDF sheets {first}–{last}; "
                "source/PDF may differ",
            )
        elif sheet > first:
            yield (
                "purpose-overflow",
                f"{file.name}: {name} reaches PDF sheet {sheet}, past opener sheet {first}",
            )


def find(page: Page) -> Iterator[Finding]:
    """Report the openings in one volume's PDF that are too long. ``line`` is the page."""
    volume = volume_of(page.file)
    if volume is None:
        yield Finding(1, "purpose-unverified", f"Cannot tell the volume of {page.file.name}")
    else:
        yield from faults(page.file, volume)


CHECK = Check(
    group="pdf",
    name="purpose-overflow",
    report_name="purpose-overflow",
    description="Chapter Purpose opener page fit in PDF",
    find=find,
    note="chapter Purpose must fit on its opener page in rendered PDF",
    suffix=".pdf",
    binary=True,
    needs="pdftotext",
    default=False,
)
