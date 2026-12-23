"""Find body text that runs into the header or footer of a page (``binder layout collisions``)."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from rich.console import Console
from rich.panel import Panel

from binder.cli.core.pdf import chapter_for_sheet, load_pdf_chapter_map
from binder.cli.layout.margin_boxes import FOOTER_FRAC
from binder.cli.layout.page_break_cause import HEADER_FRAC
from binder.cli.layout.source_map import matches_chapter
from binder.cli.layout.whitespace import MAIN_COL_RIGHT_FRAC

console = Console()


@dataclass
class CollisionFinding:
    """A header/footer collision finding."""

    sheet: int  # 1-indexed PDF sheet number
    label: str  # printed page number
    chapter: str  # enclosing chapter title
    band: str  # "header" or "footer"
    y: float  # top coordinate of the colliding text line
    snippet: str  # colliding line text


def report_collisions(
    pdf_path: Path,
    chapter_filter: Optional[List[str]] = None,
    as_csv: bool = False,
) -> bool:
    """Detect body content invading the header / footer band.

    The header band (top 6%) is reserved for the running header and
    page number; the footer band (bottom 6%) for the page number /
    bottom rule. Any body text whose line lands inside either band
    is a layout regression — most commonly caused by overly-tight
    tcolorbox padding or margin overrides.

    Chars sharing a y-baseline within 2pt are clustered as one
    logical line, so running-header content (page number + chapter
    title on slightly different baselines) is not double-counted.

    Returns False if anything was found.
    """
    if not pdf_path.exists():
        console.print(f"[red]PDF not found:[/red] {pdf_path}")
        return False
    try:
        import pdfplumber  # type: ignore
    except ImportError:
        console.print(
            "[red]pdfplumber not installed.[/red] Run: [cyan]pip install pdfplumber[/cyan]"
        )
        return False

    header_collisions: List[CollisionFinding] = []
    footer_collisions: List[CollisionFinding] = []
    chapter_starts, labels = load_pdf_chapter_map(pdf_path)
    scanned = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages):
            sheet = i + 1
            label = labels[i] if i < len(labels) else str(sheet)
            chapter = chapter_for_sheet(sheet, chapter_starts)
            if not matches_chapter(chapter, chapter_filter):
                continue
            scanned += 1
            ph = page.height
            pw = page.width
            header_bottom = ph * HEADER_FRAC
            footer_top = ph * (1.0 - FOOTER_FRAC)

            # Cluster chars within 2pt of same y as one logical line.
            lines: Dict[float, list] = {}
            for c in page.chars:
                if c["x0"] > pw * MAIN_COL_RIGHT_FRAC:
                    continue
                placed = False
                for ly in list(lines.keys()):
                    if abs(c["top"] - ly) < 2.0:
                        lines[ly].append(c)
                        placed = True
                        break
                if not placed:
                    lines[c["top"]] = [c]

            ys = sorted(lines.keys())

            # Header collision: more than one logical line in header band.
            hdr = [y for y in ys if y < header_bottom + 5]
            if len(hdr) > 1:
                snippet = _line_text(lines[hdr[1]])
                header_collisions.append(
                    CollisionFinding(
                        sheet=sheet,
                        label=label,
                        chapter=chapter,
                        band="header",
                        y=hdr[1],
                        snippet=snippet,
                    )
                )

            # Footer collision: more than one logical line in footer band.
            ftr = [y for y in ys if y > footer_top - 5]
            if len(ftr) > 1:
                snippet = _line_text(lines[ftr[0]])
                footer_collisions.append(
                    CollisionFinding(
                        sheet=sheet,
                        label=label,
                        chapter=chapter,
                        band="footer",
                        y=ftr[0],
                        snippet=snippet,
                    )
                )

    if as_csv:
        write_csv(header_collisions + footer_collisions)
        return not (header_collisions or footer_collisions)

    if not header_collisions and not footer_collisions:
        console.print(
            Panel(
                f"No header or footer collisions across {scanned} pages.",
                title="✅ Collision check clean",
                border_style="green",
            )
        )
        return True

    console.print()
    console.print(f"[bold yellow]⚠ Header collisions: {len(header_collisions)}[/bold yellow]")
    for item in header_collisions[:20]:
        console.print(
            f"  p.{item.label} sheet {item.sheet} {item.chapter} "
            f"y={item.y:.0f}: [dim]{item.snippet}[/dim]"
        )
    if len(header_collisions) > 20:
        console.print(f"  [dim]…and {len(header_collisions) - 20} more[/dim]")
    console.print(f"[bold yellow]⚠ Footer collisions: {len(footer_collisions)}[/bold yellow]")
    for item in footer_collisions[:20]:
        console.print(
            f"  p.{item.label} sheet {item.sheet} {item.chapter} "
            f"y={item.y:.0f}: [dim]{item.snippet}[/dim]"
        )
    return False


def write_csv(findings: List[CollisionFinding]) -> None:
    """Write header and footer collision findings to stdout as CSV."""
    writer = csv.writer(sys.stdout)
    writer.writerow(["chapter", "sheet", "label", "band", "y", "snippet"])
    for f in findings:
        writer.writerow(
            [
                f.chapter,
                f.sheet,
                f.label,
                f.band,
                f"{f.y:.1f}",
                f.snippet,
            ]
        )


def _line_text(line_chars: list) -> str:
    """Return a clustered line's characters in x order as text, cut to 60 characters."""
    line_chars = sorted(line_chars, key=lambda c: c["x0"])
    return "".join(c.get("text", "") for c in line_chars).strip()[:60]
