"""Say where overlapping or overflowing margin material comes from, and how to repair it.

``binder/cli/core/margin_geometry.py`` measures the boxes in a PDF. This module adds the chapter,
the source line and a suggested repair, for ``binder layout margins``, ``overlaps`` and
``release`` and for the layout plan.
"""

from __future__ import annotations

import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table

from binder.cli.core.pdf import chapter_for_sheet, load_pdf_chapter_map
from binder.cli.layout.source_map import (
    build_source_map,
    clickable_source,
    locate_text,
    matches_chapter,
    repo_root_for,
)

console = Console()


def collect_rows(
    pdf_path: Path,
    limit: int = 0,
    chapter_filter: Optional[List[str]] = None,
) -> Optional[Tuple[List[Dict[str, Any]], int, int]]:
    """Run the PyMuPDF margin-geometry scan and attach page, chapter, and source context.

    Each finding becomes a row dict holding the finding, the printed page label, the chapter
    title, and the source file, line, and section located from the finding's snippet. Findings
    outside the chapter filter are dropped. Returns ``(rows, pages_scanned, page_count)``, or
    None after printing an error when the PDF is missing or the scanner cannot be imported.
    """
    if not pdf_path.exists():
        console.print(f"[red]PDF not found:[/red] {pdf_path}")
        return None
    try:
        from binder.cli.core.margin_geometry import scan_pdf
    except ImportError:
        console.print("[red]PyMuPDF not installed.[/red] Run: [cyan]pip install pymupdf[/cyan]")
        return None

    summary = scan_pdf(pdf_path, limit=limit)
    chapter_starts, labels = load_pdf_chapter_map(pdf_path)
    source_map = build_source_map(pdf_path)
    repo_root = repo_root_for(pdf_path)

    rows: List[Dict[str, Any]] = []
    for f in summary.findings:
        label = labels[f.page - 1] if f.page - 1 < len(labels) else str(f.page)
        chapter = chapter_for_sheet(f.page, chapter_starts)
        if not matches_chapter(chapter, chapter_filter):
            continue
        src_file, src_line, section = locate_text(
            repo_root, source_map, chapter, [f.snippet] if f.snippet else []
        )
        rows.append(
            {
                "finding": f,
                "label": label,
                "chapter": chapter,
                "source_file": src_file,
                "source_line": src_line,
                "section": section,
            }
        )
    return rows, summary.pages_scanned, summary.page_count


def blocks_release(issue: str) -> bool:
    """True for release-blocking issues: body-frame bottom overflow or trim-edge overflow."""
    return issue == "body-overflow-bottom" or issue.startswith("trim-overflow-")


def print_rows(
    root: Path,
    pdf_path: Path,
    rows: List[Dict[str, Any]],
    pages_scanned: int,
    page_count: int,
    release_policy: bool = False,
) -> None:
    """Print the margin-geometry findings table and per-issue totals.

    Rows show page, chapter, colored issue, side, detail, repair strategy, source location, and
    suggested fix. With ``release_policy``, release-blocking issues are red and the rest yellow;
    otherwise only overlaps are red.
    """
    by_issue = Counter(row["finding"].issue for row in rows)
    overlaps = by_issue.get("overlap", 0)
    body_overflows = by_issue.get("body-overflow-bottom", 0)
    ob = by_issue.get("overflow-bottom", 0)
    ot = by_issue.get("overflow-top", 0)
    console.print(
        f"[bold blue]Margin geometry[/bold blue] {pdf_path.name} "
        f"[dim]({pages_scanned} of {page_count} pages, PyMuPDF bbox)[/dim]"
    )
    if rows:
        table = Table(show_header=True, header_style="bold")
        table.add_column("page", justify="right")
        table.add_column("chapter")
        table.add_column("issue")
        table.add_column("side")
        table.add_column("detail")
        table.add_column("strategy")
        table.add_column("source", overflow="fold")
        table.add_column("fix", overflow="fold")
        for row in rows:
            f = row["finding"]
            colour = issue_color(
                f.issue,
                release_policy=release_policy,
            )
            src = row["source_file"]
            if row["source_line"]:
                src += f":{row['source_line']}"
            if row["section"]:
                src += f"  [{row['section']}]"
            table.add_row(
                f"{row['label']} (sheet {f.page})",
                row["chapter"],
                f"[{colour}]{f.issue}[/{colour}]",
                f.side,
                f.detail,
                strategy_for(root, row),
                src or "[dim]?[/dim]",
                suggest_fix(root, row),
            )
        console.print(table)
    console.print(
        f"overlaps [red]{overlaps}[/red]  "
        f"body-frame [red]{body_overflows}[/red]  "
        f"overflow-bottom [yellow]{ob}[/yellow]  "
        f"overflow-top [yellow]{ot}[/yellow]  "
        f"[dim](total {len(rows)})[/dim]"
    )


def issue_color(
    issue: str,
    *,
    release_policy: bool = False,
) -> str:
    """Keep historical margin severity separate from release policy."""
    if release_policy:
        return "red" if blocks_release(issue) else "yellow"
    return "red" if issue == "overlap" else "yellow"


def write_csv(root: Path, rows: List[Dict[str, Any]]) -> None:
    """Write margin-geometry rows to stdout as CSV with strategy and suggested fix.

    Source paths become terminal hyperlinks when stdout is a TTY.
    """
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "chapter",
            "sheet",
            "label",
            "issue",
            "side",
            "detail",
            "source_file",
            "source_line",
            "section",
            "snippet",
            "layout_strategy",
            "suggested_fix",
        ]
    )
    for row in rows:
        f = row["finding"]
        writer.writerow(
            [
                row["chapter"],
                f.page,
                row["label"],
                f.issue,
                f.side,
                f.detail,
                clickable_source(row["source_file"], root),
                row["source_line"],
                row["section"],
                f.snippet,
                strategy_for(root, row),
                suggest_fix(root, row),
            ]
        )


def strategy_for(root: Path, row: Dict[str, Any]) -> str:
    """Return the repair strategy for a margin-geometry row.

    Body-frame overflow routes to ``main-flow-tighten``. Otherwise a footnote source line routes
    to ``margin-offset`` and a ``.column-margin`` source to ``margin-vspace``; remaining
    overlaps get ``margin-stack-solve``, top or bottom overflows ``margin-geometry-review``, and
    anything else ``manual-review``.
    """
    f = row["finding"]
    if f.issue == "body-overflow-bottom":
        return "main-flow-tighten"
    context = _source_context(
        root,
        row.get("source_file") or "",
        row.get("source_line") or 0,
    )
    if context == "footnote":
        return "margin-offset"
    if context == "column-margin":
        return "margin-vspace"
    if f.issue == "overlap":
        return "margin-stack-solve"
    if f.issue in {"overflow-bottom", "overflow-top"}:
        return "margin-geometry-review"
    return "manual-review"


def _source_context(root: Path, source_file: str, source_line: int) -> str:
    """Classify a source line as ``footnote``, ``column-margin``, or an empty string.

    A line starting with ``[^`` is a footnote and a line mentioning ``.column-margin`` is a
    margin block. Otherwise the file is scanned upward: an opening ``.column-margin`` div fence
    means the line sits inside a margin block, and a bare closing fence ends the search.
    Missing, unreadable, or out-of-range sources return an empty string.
    """
    if not source_file or source_line <= 0:
        return ""
    try:
        lines = (root / source_file).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    if source_line > len(lines):
        return ""

    idx = source_line - 1
    raw = lines[idx].strip()
    if raw.startswith("[^"):
        return "footnote"
    if ".column-margin" in raw:
        return "column-margin"

    open_margin_re = re.compile(r"^:{3,}\s*\{[^}]*\.column-margin\b")
    close_div_re = re.compile(r"^:{3,}\s*$")
    for i in range(idx, -1, -1):
        text = lines[i].strip()
        if open_margin_re.match(text):
            return "column-margin"
        if close_div_re.match(text):
            return ""
    return ""


def suggest_fix(root: Path, row: Dict[str, Any]) -> str:
    """Actionable source-level recipe for a native margin-geometry row."""
    f = row["finding"]
    source = row.get("source_file") or ""
    line = row.get("source_line") or 0
    source_ref = f"{source}:{line}" if source and line else source
    context = _source_context(root, source, line)

    pts = 0.0
    # Native details end with useful magnitudes such as ``= 124pt`` or
    # ``45pt below text box``. Keep this loose so future wording changes
    # still produce a conservative nudge.
    m = re.search(r"(\d+(?:\.\d+)?)pt\s+below", f.detail)
    if not m:
        m = re.search(r"=\s*(\d+(?:\.\d+)?)pt\b", f.detail)
    if m:
        pts = float(m.group(1))
    mm = math.ceil(pts * 0.35) + 2 if pts > 0 else 0

    if f.issue == "overflow-bottom":
        offset_hint = _offset_change_hint(root, source, line, -mm)
        if source_ref and mm:
            if offset_hint:
                return f"apply upward nudge near {source_ref}: {offset_hint}"
            if context == "footnote":
                return (
                    f"apply upward nudge near {source_ref}: "
                    f"try [offset=-{mm}mm] on the footnote/sidenote"
                )
            if context == "column-margin":
                return (
                    f"apply upward nudge near {source_ref}: "
                    f"try \\vspace*{{-{mm}mm}} inside .column-margin"
                )
            return (
                f"apply upward nudge near {source_ref}: "
                f"try [offset=-{mm}mm] for sidenote/footnote or "
                f"\\vspace*{{-{mm}mm}} inside .column-margin"
            )
        if source_ref:
            return (
                f"apply upward nudge near {source_ref}: footnote offset "
                "or in-block .column-margin \\vspace*"
            )
        return (
            "needs eyes: bottom overflow without source match; inspect "
            "nearest margin note/figure and nudge upward"
        )

    if f.issue == "overflow-top":
        offset_hint = _offset_change_hint(root, source, line, mm)
        if source_ref and mm:
            if offset_hint:
                return f"apply downward nudge near {source_ref}: {offset_hint}"
            if context == "footnote":
                return (
                    f"apply downward nudge near {source_ref}: "
                    f"try [offset=+{mm}mm] on the footnote/sidenote"
                )
            if context == "column-margin":
                return (
                    f"apply downward nudge near {source_ref}: "
                    f"try positive \\vspace*{{{mm}mm}} inside .column-margin"
                )
            return (
                f"apply downward nudge near {source_ref}: "
                f"try [offset=+{mm}mm] or positive in-block \\vspace*"
            )
        return "needs eyes: top overflow; move/nudge the nearest margin object down"

    if f.issue == "overlap":
        if source_ref:
            if context == "footnote":
                return (
                    f"resolve overlap near {source_ref}: adjust the "
                    "footnote [offset=...] before moving the reader anchor"
                )
            if context == "column-margin":
                return (
                    f"resolve overlap near {source_ref}: adjust in-block "
                    "\\vspace* before moving the reader anchor"
                )
            return (
                f"resolve overlap near {source_ref}: prefer in-block "
                "\\vspace* or footnote [offset=...] before moving the "
                "reader anchor"
            )
        return (
            "needs eyes: overlap without source match; inspect same-page "
            "margin figure/sidenote stack"
        )

    return "manual review"


def _offset_change_hint(
    root: Path,
    source_file: str,
    source_line: int,
    delta_mm: int,
) -> str:
    """Return a hint to shift a line's ``[offset=Nmm]`` by ``delta_mm``, or an empty string.

    The hint is empty when the source file, line, or delta is missing, the file cannot be read,
    or the line has no offset marker.
    """
    if not source_file or not source_line or not delta_mm:
        return ""
    try:
        lines = (root / source_file).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    if source_line > len(lines):
        return ""
    line = lines[source_line - 1]
    m = re.search(r"\[offset=([+-]?\d+(?:\.\d+)?)mm\]", line)
    if not m:
        return ""
    old = float(m.group(1))
    new = old + delta_mm
    old_s = f"{old:g}"
    new_s = f"{new:g}"
    return f"change [offset={old_s}mm] to [offset={new_s}mm]"
