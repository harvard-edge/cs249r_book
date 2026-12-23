"""Shared PDF path resolution and outline/chapter-map helpers for Binder core.

Owns volume-to-PDF filename resolution, build-log discovery with staleness
checks, and PDF bookmark/page-label parsing for ``binder/topics/pdf`` and
``commands/layout.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

from binder.cli.core.project_config import resolve_volume_names, resolve_volume_pdf

# A log written well before the PDF it would vouch for is describing a
# different render. Allow a small window because LuaLaTeX writes the log moments
# before the PDF is finalized and copied into _build.
LOG_STALENESS_TOLERANCE_S = 300.0

FOOTER_FRAC = 0.06  # the bottom 6% of a page holds the footer and page number


class _PdfVolumeMap(dict):
    """Dictionary that dynamically resolves PDF artifact filenames for arbitrary volumes."""

    def __getitem__(self, volume: str) -> str:
        """Resolve PDF artifact filename for volume key.

        Returns explicit dictionary mapping if present; otherwise delegates to
        ``resolve_volume_pdf`` (backed by ``books/config/binder/binder.yaml``
        with dynamic numeric/capitalized fallbacks).
        """
        if volume in self:
            return super().__getitem__(volume)
        return resolve_volume_pdf(volume)

    def get(self, volume: str, default: Optional[str] = None) -> str:
        """Resolve PDF artifact filename for volume key with dynamic fallback."""
        return self[volume]


PDF_BY_VOLUME = _PdfVolumeMap({
    vol: resolve_volume_pdf(vol) for vol in resolve_volume_names()
})


def default_pdf_path(quarto_dir: Path, volume: str) -> Path:
    """Return the expected built PDF path, ``<quarto_dir>/_build/pdf-<volume>/<filename>``."""
    return quarto_dir / "_build" / f"pdf-{volume}" / resolve_volume_pdf(volume, quarto_dir)


def default_log_path(quarto_dir: Path, volume: str) -> Path | None:
    """Locate the LuaLaTeX log for ``volume``, or None when it cannot be trusted.

    The post-render hook saves the current log beside the volume PDF as
    ``latex-build.log``. Older builds may retain a named sibling log in the
    Quarto directory. A log older than the PDF beyond
    ``LOG_STALENESS_TOLERANCE_S`` is treated as stale and ignored.
    """
    pdf_path = default_pdf_path(quarto_dir, volume)
    candidates = (
        pdf_path.parent / "latex-build.log",
        quarto_dir / Path(resolve_volume_pdf(volume, quarto_dir)).with_suffix(".log").name,
    )
    candidate = max(
        (path for path in candidates if path.is_file()),
        key=lambda path: path.stat().st_mtime_ns,
        default=None,
    )
    if candidate is None:
        return None
    if pdf_path.is_file():
        if candidate.stat().st_mtime < pdf_path.stat().st_mtime - LOG_STALENESS_TOLERANCE_S:
            return None
    return candidate


def load_pdf_chapter_map(
    pdf_path: Path,
) -> Tuple[List[Tuple[int, str]], List[str]]:
    """Return ``(chapter_starts, labels)`` for a built PDF.

    ``chapter_starts``: ``[(start_sheet_1indexed, title)]`` for top-level outline
        entries only, sorted ascending by start sheet.
    ``labels``: list of printed page labels indexed by 0-based page index,
        same length as ``pdf.pages``. Falls back to 1-based sheet numbers
        when ``/PageLabels`` are missing.
    """
    try:
        import pypdf  # type: ignore
    except ImportError:
        print(
            "binder layout: pypdf is not installed, so findings will not name their chapter "
            "or printed page label (pip install pypdf)",
            file=sys.stderr,
        )
        return [], []

    try:
        reader = pypdf.PdfReader(str(pdf_path))
    except Exception as exc:
        print(
            f"binder layout: could not read the outline of {pdf_path} "
            f"({type(exc).__name__}: {exc}), so findings will not name their chapter",
            file=sys.stderr,
        )
        return [], []

    n = len(reader.pages)

    try:
        labels = list(reader.page_labels or [])
    except Exception:
        labels = []
    if len(labels) < n:
        labels.extend(str(i + 1) for i in range(len(labels), n))

    chapter_starts: List[Tuple[int, str]] = []
    try:
        outline = reader.outline or []
    except Exception as exc:
        print(
            f"binder layout: could not read the bookmarks of {pdf_path} "
            f"({type(exc).__name__}: {exc}), so findings will not name their chapter",
            file=sys.stderr,
        )
        outline = []
    for item in outline:
        if isinstance(item, list):
            continue
        try:
            page0 = reader.get_destination_page_number(item)
            title = getattr(item, "title", None) or "(untitled)"
            chapter_starts.append((page0 + 1, title))
        except Exception:
            continue
    chapter_starts.sort(key=lambda x: x[0])
    return chapter_starts, labels


def chapter_for_sheet(
    sheet_1indexed: int,
    chapter_starts: List[Tuple[int, str]],
) -> str:
    """Return the title of the chapter whose range contains *sheet_1indexed*."""
    if not chapter_starts:
        return "(no outline)"
    current = "Frontmatter"
    for start, title in chapter_starts:
        if start <= sheet_1indexed:
            current = title
        else:
            break
    return current
