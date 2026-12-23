r"""The log of the PDF build has no warnings about lost or misplaced text.

Some faults are easiest to see in the log::

    Missing character: There is no × (U+00D7) in font lmroman10-regular!
    Overfull \hbox (35.0pt too wide) in paragraph at lines 100--102
    Overfull \vbox (48.5pt too high) has occurred while \output is active [17]

A missing character leaves no mark on the page, so any is a fault. Overfull boxes are common
and mostly harmless, so only those of 20 points or more count.

This is part of ``check pdf --scope verify``.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from binder.cli.core.project_config import resolve_volume_names, resolve_volume_pdf
from binder.topics.check import Finding
from binder.topics.pdf.built import counted

_TOO_MUCH = 20.0  # points
_CROSSREF = re.compile(r"Unable to resolve crossref (@(?:sec|fig|tbl|eq|lst|algo)-[\w.-]+)")
_TOO_WIDE = re.compile(r"Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide\).*?lines (\d+)")
_TOO_HIGH = re.compile(
    r"Overfull \\vbox \((\d+(?:\.\d+)?)pt too high\)[^\n\[]*(?:\[(\d+)\])?"  # [N] is the page
)
_LOST = "Missing character: There is no "
_LOST_DETAIL = re.compile(rf"{_LOST}(.+?) in font ([^\n!]+?)!?\s*$", re.M)
_COVER = re.compile(r"vol[1-4]/([^/]+)/images/png/cover_")
CODES = ("quarto-crossref-warning", "overfull-hbox", "overfull-vbox", "missing-glyph")


def faults(log: Path) -> Iterator[Finding]:
    """Yield the problems that a build log records."""
    text = log.read_text(encoding="utf-8", errors="replace")
    for found, count in sorted(Counter(_CROSSREF.findall(text)).items()):
        message = f"{found} flagged in build log (Unable to resolve crossref)"
        yield counted("quarto-crossref-warning", message, count)
    yield from _too_wide(text, log)
    yield from _too_high(text)
    yield from _lost_characters(text)


def _too_wide(text: str, log: Path) -> Iterator[Finding]:
    """Report tables, figures, and code that stick out of the text block, by chapter."""
    wide = [(float(points), int(line)) for points, line in _TOO_WIDE.findall(text)]
    wide = [(points, line) for points, line in wide if points >= _TOO_MUCH]
    if not wide:
        return
    starts = _chapter_starts(log)
    by_chapter = defaultdict(list)
    for points, line in wide:
        index = max(bisect_right([start for start, _ in starts], line) - 1, 0)
        by_chapter[starts[index][1] if starts else "unknown"].append(points)
    details = "; ".join(
        f"{chapter}: {len(found)} overflow(s), worst {max(found):.0f}pt"
        for chapter, found in sorted(by_chapter.items(), key=lambda item: -max(item[1]))
    )
    message = (
        f"{len(wide)} overfull \\hbox >= {_TOO_MUCH:.0f}pt (worst: {max(wide)[0]:.0f}pt). "
        f"By chapter: {details}"
    )
    yield counted("overfull-hbox", message, len(wide))


def _chapter_starts(log: Path) -> list[tuple[int, str]]:
    """Return the line of the ``.tex`` file where each chapter starts, by its cover image."""
    volumes = [Path(resolve_volume_pdf(volume)) for volume in resolve_volume_names()]
    names = [log.with_suffix(".tex").name, *(pdf.with_suffix(".tex").name for pdf in volumes)]
    source = next((log.parent / name for name in names if (log.parent / name).is_file()), None)
    if source is None:
        return []
    lines = source.read_text(errors="replace").splitlines()
    covers = ((number, _COVER.search(line)) for number, line in enumerate(lines, 1))
    return [(number, cover[1]) for number, cover in covers if cover]


def _too_high(text: str) -> Iterator[Finding]:
    """Report tables, boxes, and margin notes that run off the bottom of the page."""
    high = [(float(points), page) for points, page in _TOO_HIGH.findall(text)]
    high = [(points, page) for points, page in high if points >= _TOO_MUCH]
    if not high:
        return
    pages = sorted({page for _, page in high if page}, key=int)
    message = (
        f"{len(high)} overfull \\vbox >= {_TOO_MUCH:.0f}pt (worst: {max(high)[0]:.0f}pt)."
        + (f" pages: {', '.join(pages)}." if pages else "")
        + " Run `binder layout margins <pdf>` to localize margin overflow."
    )
    yield counted("overfull-vbox", message, len(high))


def _lost_characters(text: str) -> Iterator[Finding]:
    """Report characters that the font does not have.

    LaTeX may wrap a long line of its log in the middle of a warning. The total counts the
    start of each warning, so a wrapped one loses its details but is still reported.
    """
    total = text.count(_LOST)
    if not total:
        return
    # A font's name may end in options: [NimbusRoman-Regular]:mode=node;script=latn
    lost = Counter(
        (character.strip(), font.split(":", 1)[0].strip().strip("[]"))
        for character, font in _LOST_DETAIL.findall(text)
    )
    if lost:
        where = f"across {len(lost)} glyph/font pair(s)"
        details = " " + "; ".join(
            f"{character!r} missing from {font} (x{count})"
            for (character, font), count in lost.most_common(5)
        )
        if len(lost) > 5:
            details += f"; +{len(lost) - 5} more glyph/font pair(s)"
        if total > lost.total():
            details += f"; {total - lost.total()} further warning(s) too wrapped to attribute"
    else:
        where = "(detail unavailable)"
        details = (
            " Log lines appear wrapped, so the per-glyph breakdown is unavailable; "
            "grep the log for 'Missing character'."
        )
    message = (
        f"{total} dropped character(s) {where} — this text is absent from the printed page."
        f"{details}"
    )
    yield counted("missing-glyph", message, total)
