"""Find margin notes and figures that run past the footer, with pdfplumber.

This is the older scan, for ``binder layout margins --legacy``.
``margin_geometry_report.py`` holds the scan that ``binder layout margins`` uses by default.
"""

from __future__ import annotations

import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from binder.cli.core.pdf import chapter_for_sheet, load_pdf_chapter_map
from binder.cli.layout.margin_boxes import (
    FOOTER_FRAC,
    baseline_crowding,
    graphic_objects,
    image_text_overlaps,
    page_overflow,
    text_lines,
)
from binder.cli.layout.source_map import (
    build_source_map,
    clickable_source,
    locate_text,
    matches_chapter,
    repo_root_for,
)

console = Console()


@dataclass
class MarginFinding:
    """A margin figure/note layout finding."""

    sheet: int  # 1-indexed PDF sheet number
    label: str  # printed page number
    chapter: str  # enclosing chapter title
    signal: str  # "image", "caption/text", or both
    over_pts: float  # how far past the footer line (pts); + = below
    off_page: bool  # content extends beyond the physical page edge
    snippet: str = ""  # lowest margin-line text (for grepping source)
    source_file: str = ""  # QMD chapter file, relative to repo root
    source_line: int = 0  # 1-indexed line of the matching caption
    section: str = ""  # nearest preceding H2/H3 header
    issue: str = "overflow"  # overflow | baseline-crowding | image-text-overlap
    severity: str = "error"  # error blocks the margin gate; warning is audit-only
    related: str = ""  # paired text/object snippet for overlap findings


def collect_findings(
    pdf_path: Path,
    tol: float = 2.0,
    limit: int = 0,
    chapter_filter: Optional[List[str]] = None,
    include_overlaps: bool = False,
) -> Tuple[List[MarginFinding], int]:
    """Return the findings, and how many pages were read. Prints nothing."""
    import pdfplumber  # type: ignore

    chapter_starts, labels = load_pdf_chapter_map(pdf_path)
    source_map = build_source_map(pdf_path)

    # Resolve repo root once for source-line lookups.
    repo_root = repo_root_for(pdf_path)

    findings: List[MarginFinding] = []
    scanned = 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        n_pages = len(pdf.pages)
        n_scan = n_pages if limit <= 0 else min(limit, n_pages)
        for i in range(n_scan):
            page = pdf.pages[i]
            sheet = i + 1
            pw, ph = page.width, page.height
            footer_top = ph * (1.0 - FOOTER_FRAC)
            chapter = chapter_for_sheet(sheet, chapter_starts)
            if not matches_chapter(chapter, chapter_filter):
                continue
            scanned += 1
            label = labels[i] if i < len(labels) else str(sheet)

            margin_text_lines = text_lines(pw, page.chars)
            line_texts = [line["text"] for line in margin_text_lines]
            margin_graphics = graphic_objects(pw, page.images, page.rects, page.curves)

            over_chars, over_imgs = page_overflow(pw, ph, page.chars, margin_graphics, tol)

            if over_chars or over_imgs:
                bottoms = [c["bottom"] for c in over_chars] + [im["bottom"] for im in over_imgs]
                max_bottom = max(bottoms)
                over_pts = max_bottom - footer_top
                off_page = max_bottom > ph
                sig = []
                if over_imgs:
                    sig.append("image")
                if over_chars:
                    sig.append("caption/text")
                signal = "+".join(sig)
                snippet = line_texts[-1] if line_texts else ""
                src_file, src_line, section = locate_text(
                    repo_root, source_map, chapter, line_texts
                )
                findings.append(
                    MarginFinding(
                        sheet=sheet,
                        label=label,
                        chapter=chapter,
                        signal=signal,
                        over_pts=over_pts,
                        off_page=off_page,
                        snippet=snippet,
                        source_file=src_file,
                        source_line=src_line,
                        section=section,
                    )
                )

            if include_overlaps:
                crowding = baseline_crowding(pw, page.chars)
                if crowding:
                    prev, cur, deficit = max(crowding, key=lambda item: item[2])
                    overlap_lines = [prev["text"], cur["text"]]
                    src_file, src_line, section = locate_text(
                        repo_root, source_map, chapter, overlap_lines
                    )
                    findings.append(
                        MarginFinding(
                            sheet=sheet,
                            label=label,
                            chapter=chapter,
                            signal="caption/text",
                            over_pts=deficit,
                            off_page=False,
                            snippet=cur["text"],
                            source_file=src_file,
                            source_line=src_line,
                            section=section,
                            issue="baseline-crowding",
                            severity="warning",
                            related=prev["text"],
                        )
                    )

                image_overlaps = image_text_overlaps(pw, page.chars, margin_graphics)
                if image_overlaps:
                    line, im, y_overlap = max(image_overlaps, key=lambda item: item[2])
                    src_file, src_line, section = locate_text(
                        repo_root, source_map, chapter, [line["text"]]
                    )
                    if src_line <= 0:
                        continue
                    related = (
                        f"image {im.get('x0', 0):.0f},"
                        f"{im.get('top', 0):.0f}-"
                        f"{im.get('bottom', 0):.0f}"
                    )
                    findings.append(
                        MarginFinding(
                            sheet=sheet,
                            label=label,
                            chapter=chapter,
                            signal="image+caption/text",
                            over_pts=y_overlap,
                            off_page=False,
                            snippet=line["text"],
                            source_file=src_file,
                            source_line=src_line,
                            section=section,
                            issue="image-text-overlap",
                            severity="warning",
                            related=related,
                        )
                    )

    return findings, scanned


def print_report(findings: List[MarginFinding], scanned: int, pdf_path: Path) -> None:
    """Print the legacy margin-overflow report as a clean panel or a findings table.

    Errors come first, then larger overflows; off-page findings are marked, and a closing note
    lists the repair options.
    """
    if not findings:
        console.print(
            Panel(
                f"No margin overflow across {scanned} pages — every margin "
                f"figure/note sits on-page.",
                title="✅ Margin check clean",
                border_style="green",
            )
        )
        return
    errors = [f for f in findings if f.severity == "error"]
    warnings = [f for f in findings if f.severity != "error"]
    console.print()
    if errors:
        console.print(
            f"[bold red]✗ {len(errors)} blocking margin overflow"
            f"{'s' if len(errors) != 1 else ''}[/bold red] "
            f"[dim]+ {len(warnings)} warning candidate"
            f"{'s' if len(warnings) != 1 else ''}[/dim]"
        )
    else:
        console.print(
            f"[bold yellow]⚠ {len(warnings)} margin warning candidate"
            f"{'s' if len(warnings) != 1 else ''}[/bold yellow] "
            f"[dim](no blocking footer/off-page overflow)[/dim]"
        )
    table = Table(show_header=True, header_style="bold")
    table.add_column("page", justify="right")
    table.add_column("chapter")
    table.add_column("issue")
    table.add_column("sev")
    table.add_column("signal")
    table.add_column("pts", justify="right")
    table.add_column("source", overflow="fold")
    for f in sorted(findings, key=lambda r: (r.severity != "error", -r.over_pts)):
        over = f"{f.over_pts:.0f}pt"
        if f.off_page:
            over += " ⎋"  # off the physical page edge
        src = f.source_file
        if f.source_line:
            src += f":{f.source_line}"
        if f.section:
            src += f"  [{f.section}]"
        table.add_row(
            f"{f.label} (sheet {f.sheet})",
            f.chapter,
            f.issue,
            f.severity,
            f.signal,
            over,
            src or "[dim]?[/dim]",
        )
    console.print(table)
    console.print(
        "[dim]⎋ = past the physical page edge. Fix per figure-margin.md "
        "§7: reposition the .column-margin block to a footnote-sparse, "
        "mid-page anchor, shorten the caption, or cut it (§0 gate). "
        "Overlap/crowding rows are warning-level candidates and require "
        "visual confirmation.[/dim]"
    )


def write_csv(root: Path, findings: List[MarginFinding]) -> None:
    """Write legacy margin findings to stdout as CSV with a suggested fix per row."""
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "chapter",
            "sheet",
            "label",
            "issue",
            "severity",
            "signal",
            "over_pts",
            "off_page",
            "source_file",
            "source_line",
            "section",
            "snippet",
            "related",
            "suggested_fix",
        ]
    )
    for f in findings:
        writer.writerow(
            [
                f.chapter,
                f.sheet,
                f.label,
                f.issue,
                f.severity,
                f.signal,
                f"{f.over_pts:.1f}",
                int(f.off_page),
                clickable_source(f.source_file, root),
                f.source_line,
                f.section,
                f.snippet,
                f.related,
                _suggest_fix(root, f),
            ]
        )


def _margin_block(root: Path, f: MarginFinding) -> Optional[Tuple[int, str]]:
    """Resolve a margin finding to its source ``.column-margin`` block.

    The scanner's ``source_line`` is a prose-anchor guess that can sit
    hundreds of lines from the real figure (auto-layout.md §2.4), so scan
    the chapter for ``.column-margin`` blocks and pick the one nearest the
    anchor, disambiguating by the caption snippet when several sit close.
    Returns ``(block_line, asset_basename)`` (1-indexed) or ``None`` when no
    block is found near the anchor — a "needs eyes" case, usually a body
    table or a mis-anchored object.
    """
    if not f.source_file or not f.source_line:
        return None
    try:
        text = (root / f.source_file).read_text(encoding="utf-8")
    except OSError:
        return None
    lines = text.splitlines()
    want = re.sub(r"[^a-z0-9]", "", f.snippet.lower())
    best: Optional[Tuple[Tuple[int, int], int, str]] = None
    for i, line in enumerate(lines):
        if ".column-margin" not in line:
            continue
        dist = abs(i + 1 - f.source_line)
        if dist > 40:
            continue
        asset, caption = "", ""
        for j in range(i + 1, min(len(lines), i + 6)):
            if lines[j].strip() == ":::":
                break
            m = re.search(r"images/[\w/.-]+/([\w.-]+\.(?:svg|png|jpg))", lines[j])
            if m and not asset:
                asset = m.group(1)
            stripped = lines[j].strip()
            if stripped.startswith("*") and stripped.endswith("*"):
                caption = stripped
        cap = re.sub(r"[^a-z0-9]", "", caption.lower())
        matched = bool(want) and bool(cap) and (want in cap or cap[-12:] in want)
        key = (0 if matched else 1, dist)
        if best is None or key < best[0]:
            best = (key, i + 1, asset or "(no asset)")
    if best is None:
        return None
    return (best[1], best[2])


def _suggest_fix(root: Path, f: MarginFinding) -> str:
    """Actionable one-line fix recipe for a margin overflow.

    Seeds the nudge as ``ceil(over_pts * 0.45) + 2`` mm — the 0.45
    pre-absorbs the ~18% a ``\\vspace*`` loses inside a marginnote
    (auto-layout.md §2) — then classifies figure vs footnote and resolves
    the target block by asset rather than the scanner's line guess. Returns
    an empty string for non-overflow rows.
    """
    if not f.over_pts or f.over_pts <= 0:
        return ""
    mm = math.ceil(f.over_pts * 0.45) + 2
    block = _margin_block(root, f)
    if block:
        line, asset = block
        return f"\\vspace*{{-{mm}mm}} in .column-margin ({asset}) @ {f.source_file}:{line}"
    if "image" in f.signal:
        return (
            "needs eyes: image overflow with no .column-margin nearby "
            "(likely a body table or mis-anchored figure)"
        )
    return f"[offset=-{mm}mm] on the footnote near {f.source_file}:{f.source_line}"
