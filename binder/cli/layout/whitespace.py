"""Find pages of a built PDF that end with a large gap in the main column.

Used by ``binder layout check`` and by the layout plan. Each flagged page names the block that
probably forced the break, its place in the source, and a suggested repair.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from rich.console import Console

from binder.cli.core.pdf import chapter_for_sheet, load_pdf_chapter_map
from binder.cli.layout.margin_boxes import FOOTER_FRAC
from binder.cli.layout.page_break_cause import HEADER_FRAC, guess_cause
from binder.cli.layout.source_map import (
    build_source_map,
    callout_block_for_line,
    find_section,
    find_source_line,
    matches_chapter,
    repo_root_for,
    suggest_callout_break_fix,
)

MAIN_COL_RIGHT_FRAC = 0.55  # the main column ends about 55% across the page

console = Console()


@dataclass
class PageReport:
    """One main-column page flagged for excessive bottom whitespace.

    Holds the measured gap, the best-effort guess at the next-page element that forced the break,
    and, once the page crosses the threshold, the source location, class, action, and layout
    strategy filled in by ``collect_reports``.
    """

    sheet: int  # 1-indexed PDF sheet number
    label: str  # printed page number ("59", "iii", etc.)
    chapter: str  # enclosing top-level outline title
    whitespace_pts: float  # vertical gap, in PDF points
    whitespace_frac: float  # gap / usable_text_height
    body_bottom_y: float  # y of last char in main column
    usable_bottom_y: float  # y of footer band top
    cause: str  # best-effort guess for next-page culprit
    detail: str = ""  # caption / heading / title of the next-page element
    size_hint: str = ""  # element size: "10 rows", "380pt tall", etc.
    fix_hint: str = ""  # one-word suggested fix
    is_frontmatter: bool = False  # roman-numbered page (likely intentional gap)
    # ---- actionable fields ----
    source_file: str = ""  # QMD chapter file, relative to repo root
    source_line: int = 0  # 1-indexed line where the detail text appears
    section: str = ""  # nearest preceding H2/H3 header text
    next_page_starts_chapter: bool = False  # next sheet is a chapter opener
    klass: str = ""  # A | B | C | D classification
    action: str = ""  # recommended action (try-move-up / accept-…)
    layout_strategy: str = ""  # machine route for auto-layout repair


def collect_reports(
    root: Path,
    pdf_path: Path,
    threshold: float,
    limit: int = 0,
    chapter_filter: Optional[List[str]] = None,
) -> Optional[Tuple[List[PageReport], int]]:
    """Scan a PDF for main-column pages whose bottom gap meets the threshold.

    Only the first ``limit`` pages are scanned (all when 0), and pages outside the chapter
    filter are skipped without being counted. Each flagged page records whether the next sheet
    opens a chapter, its source QMD, the matching source line and section when the repository
    root is found, and its class, action, and layout strategy. Returns ``(flagged_reports,
    pages_scanned)``, or None after printing an error when the PDF is missing or pdfplumber is
    not installed.
    """
    if not pdf_path.exists():
        console.print(f"[red]PDF not found:[/red] {pdf_path}")
        return None

    try:
        import pdfplumber  # type: ignore
    except ImportError:
        console.print(
            "[red]pdfplumber not installed.[/red] Run: [cyan]pip install pdfplumber[/cyan]"
        )
        return None

    chapter_starts, labels = load_pdf_chapter_map(pdf_path)
    source_map = build_source_map(pdf_path)
    chapter_start_sheets = {start for start, _ in chapter_starts}
    repo_root = repo_root_for(pdf_path)

    flagged: List[PageReport] = []
    scanned = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        n_pages = len(pdf.pages)
        n_scan = n_pages if limit <= 0 else min(limit, n_pages)

        for i in range(n_scan):
            page = pdf.pages[i]
            next_page = pdf.pages[i + 1] if i + 1 < n_pages else None
            sheet = i + 1
            label = labels[i] if i < len(labels) else str(sheet)
            chapter = chapter_for_sheet(sheet, chapter_starts)
            if not matches_chapter(chapter, chapter_filter):
                continue
            report = scan_page(page, next_page, sheet, label, chapter)
            scanned += 1
            if report and report.whitespace_frac >= threshold:
                # Enrich with source-locator + class/action fields.
                report.next_page_starts_chapter = (sheet + 1) in chapter_start_sheets
                qmd_path = source_map.get(chapter)
                if qmd_path is not None:
                    report.source_file = str(qmd_path)
                    if repo_root is not None:
                        abs_path = repo_root / qmd_path
                        line_num = find_source_line(abs_path, report.detail, allow_short=False)
                        report.source_line = line_num
                        if line_num > 0:
                            report.section = find_section(abs_path, line_num)
                report.klass, report.action = classify(report)
                report.layout_strategy = strategy_for(root, report)
                flagged.append(report)

    return flagged, scanned


def scan_page(page, next_page, sheet: int, label: str, chapter: str) -> Optional[PageReport]:
    """Measure bottom whitespace in a page's main column and guess the next-page culprit.

    Body text is every character left of the main-column boundary and outside the header and
    footer bands. The gap runs from the lowest body character to the footer band and is
    normalized by the usable column height. Returns None when the page has no body text; the
    caller applies the threshold.
    """
    chars = page.chars
    if not chars:
        return None

    page_h = page.height
    page_w = page.width

    header_y = page_h * HEADER_FRAC  # top band
    footer_y = page_h * (1.0 - FOOTER_FRAC)  # bottom band
    main_col_max_x = page_w * MAIN_COL_RIGHT_FRAC

    # Main-column chars only: exclude margin notes (right side) and
    # header/footer bands.
    body_chars = [
        c
        for c in chars
        if c["x0"] < main_col_max_x and c["top"] > header_y and c["bottom"] < footer_y
    ]
    if not body_chars:
        return None

    body_bottom = max(c["bottom"] for c in body_chars)

    usable_height = footer_y - header_y
    whitespace_pts = footer_y - body_bottom
    # Normalize against usable column height, not full page.
    whitespace_frac = whitespace_pts / usable_height if usable_height > 0 else 0.0

    if next_page is None:
        cause, detail, size_hint = "end-of-document", "", ""
    else:
        cause, detail, size_hint = guess_cause(next_page)

    return PageReport(
        sheet=sheet,
        label=label,
        chapter=chapter,
        whitespace_pts=whitespace_pts,
        whitespace_frac=whitespace_frac,
        body_bottom_y=body_bottom,
        usable_bottom_y=footer_y,
        cause=cause,
        detail=detail,
        size_hint=size_hint,
        fix_hint=_fix_hint(cause, size_hint),
        is_frontmatter=_is_frontmatter_label(label),
    )


def _is_frontmatter_label(label: str) -> bool:
    """Detect roman-numeral printed page labels (frontmatter)."""
    if not label:
        return False
    s = label.strip().lower()
    return bool(s) and all(c in "ivxlcdm" for c in s)


def _fix_hint(cause: str, size_hint: str) -> str:
    """One-word suggested fix per culprit class."""
    if cause == "table":
        # Extract row count from size_hint if present.
        rows = 0
        if "rows" in size_hint:
            try:
                rows = int(size_hint.split()[0])
            except (ValueError, IndexError):
                rows = 0
        if rows >= 6:
            return "longtable?"
        if rows > 0:
            return "shrink/keep"
        return "longtable?"
    if cause == "figure":
        return "fig-pos?"
    if cause == "heading":
        return "relax-penalty?"
    if cause == "paragraph":
        return "rewrite"
    if cause == "callout/box":
        return "tcbbreak"
    if cause == "delayed-opener":
        return "opener"
    if cause == "end-of-document":
        return "ignore"
    return "manual"


def classify(report: PageReport) -> Tuple[str, str]:
    """Return (class, action) for a flagged page.

    Class definitions:
      A — Likely movable (callout/table/figure overshoot)
      B — Accept or pattern-α split (very long block)
      C — Chapter-end natural whitespace (next page starts chapter)
      D — Heading orphan-prevention (structural)
    """
    if report.next_page_starts_chapter:
        return ("C", "accept-chapter-end")
    if report.cause == "heading":
        return ("D", "accept-orphan")
    if report.cause == "delayed-opener":
        return ("D", "accept-opener")
    if report.cause == "end-of-document":
        return ("C", "filter-end-of-doc")
    if report.cause in ("table", "figure", "callout/box"):
        # Big gaps are likely too large to be movable.
        if report.whitespace_frac >= 0.55:
            return ("B", "accept-or-split")
        return ("A", "try-move-up")
    if report.cause == "paragraph":
        return ("A", "try-move-up")
    return ("?", "manual-review")


def strategy_for(root: Path, report: PageReport) -> str:
    """Return the auto-layout strategy bucket for a whitespace finding.

    The bucket is intentionally coarser than ``suggested_fix``: downstream
    automation can route a row to the right repair algorithm before the
    exact source edit is chosen.
    """
    if report.next_page_starts_chapter:
        return "accept-chapter-break"
    if report.cause == "end-of-document":
        return "accept-end-of-doc"
    if report.cause in {"heading", "delayed-opener"}:
        return "accept-structural-opener"
    if report.cause == "callout/box":
        if _inside_callout(root, report):
            return "callout-tcbbreak"
        if report.source_file and report.source_line:
            return "source-flow-callout-adjacent"
        return "callout-localize"
    if report.cause == "table":
        return "table-source-flow"
    if report.cause == "figure":
        return "figure-source-flow"
    if report.cause == "paragraph":
        return "paragraph-source-flow"
    return "manual-review"


def _inside_callout(root: Path, report: PageReport) -> bool:
    """True when a whitespace finding's source line is inside a callout block."""
    if not report.source_file or report.source_line <= 0:
        return False
    qmd_path = root / report.source_file
    return callout_block_for_line(qmd_path, report.source_line) is not None


def suggest_fix(root: Path, report: PageReport) -> str:
    """Map a bottom-whitespace finding to the Zeljko layout device."""
    if report.next_page_starts_chapter:
        return "accept: structural chapter break"
    if report.cause == "end-of-document":
        return "accept/filter: end-of-document whitespace"
    loc = (
        f"{report.source_file}:{report.source_line}"
        if report.source_file and report.source_line
        else report.source_file
    )
    where = f" near {loc}" if loc else ""
    if report.cause == "table":
        return (
            "source-flow first: move the lead-in directly above the table"
            f"{where}; then retune tbl-colwidths/alignment or split only "
            "if the rendered table is still too tall"
        )
    if report.cause == "figure":
        return (
            "source-flow first: move lead-in above and interpretation below"
            f"{where}; then reduce figure height in small steps if needed"
        )
    if report.cause == "callout/box":
        return suggest_callout_break_fix(
            root,
            report.source_file,
            report.source_line,
            report.detail,
        )
    if report.cause == "heading":
        return (
            "usually accept orphan prevention; if repeated, use a PDF-only "
            "\\newpage before the heading rather than micro-spacing"
        )
    if report.cause == "delayed-opener":
        return (
            "usually accept: next page is an opener/part page whose design "
            "starts below the scan zone"
        )
    if report.cause == "paragraph":
        return (
            "source-flow/prose fix: move or lightly rewrite the paragraph"
            f"{where} so the previous page can fill naturally"
        )
    return "manual review: inspect the next-page block and choose the smallest rendered-PDF fix"
