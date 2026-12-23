"""Print the pages that ``binder layout check`` flagged, as tables or as CSV."""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from binder.cli.layout.source_map import clickable_source
from binder.cli.layout.whitespace import PageReport, strategy_for, suggest_fix

console = Console()


def print_report(
    root: Path,
    flagged: List[PageReport],
    scanned: int,
    threshold: float,
    pdf_path: Path,
    total_flagged: int = 0,
) -> None:
    """Print the rich whitespace report grouped by chapter.

    Chapters appear in order of their first flagged sheet, and pages within a chapter run back
    to front to match the recommended fix order. Summary lines count findings by culprit, fix
    hint, and strategy, and note when filters hid rows. A clean panel is printed when nothing is
    flagged.
    """
    if not flagged:
        extra = ""
        if total_flagged and total_flagged != len(flagged):
            extra = f" (filtered from {total_flagged} unfiltered flags)"
        console.print(
            Panel(
                f"No pages exceeded {int(threshold * 100)}% bottom whitespace "
                f"across {scanned} pages{extra}.",
                title="✅ Layout check clean",
                border_style="green",
            )
        )
        return

    # Group by chapter; sort each group DESCENDING by sheet so the
    # natural read order matches the fix order (back-to-front within
    # a chapter, so earlier fixes don't shift later diagnoses).
    by_chapter: Dict[str, List[PageReport]] = defaultdict(list)
    for r in flagged:
        by_chapter[r.chapter].append(r)
    # Chapter order: by first-flagged sheet ascending, so the report
    # reads forward through the book even though each chapter is
    # internally descending.
    chapter_order = sorted(
        by_chapter.keys(),
        key=lambda c: min(r.sheet for r in by_chapter[c]),
    )

    cause_counts = Counter(r.cause for r in flagged)
    summary = ", ".join(f"{n}× {c}" for c, n in cause_counts.most_common())

    console.print()
    filter_note = ""
    if total_flagged and total_flagged != len(flagged):
        filter_note = f" [dim](filtered from {total_flagged} total)[/dim]"
    console.print(
        f"[bold yellow]⚠ {len(flagged)}/{scanned} pages flagged[/bold yellow]"
        f"{filter_note} "
        f"[dim](≥{int(threshold * 100)}% bottom whitespace · "
        f"fix order: back-to-front within chapter)[/dim]"
    )
    console.print(f"[dim]by culprit: {summary}[/dim]")
    fix_counts = Counter(r.fix_hint for r in flagged)
    fix_summary = ", ".join(f"{n}× {h}" for h, n in fix_counts.most_common())
    console.print(f"[dim]by fix hint: {fix_summary}[/dim]")
    strategy_counts = Counter((r.layout_strategy or strategy_for(root, r)) for r in flagged)
    strategy_summary = ", ".join(f"{n}× {h}" for h, n in strategy_counts.most_common())
    console.print(f"[dim]by strategy: {strategy_summary}[/dim]")

    for chapter in chapter_order:
        rows = sorted(by_chapter[chapter], key=lambda x: -x.sheet)
        console.print()
        console.print(
            Rule(
                f"[bold magenta]{chapter}[/bold magenta] "
                f"[dim]({len(rows)} page{'s' if len(rows) != 1 else ''})[/dim]",
                style="magenta",
                align="left",
            )
        )

        table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
        table.add_column("p.", justify="right", style="cyan", width=5)
        table.add_column("sheet", justify="right", style="dim", width=6)
        table.add_column("gap%", justify="right", style="yellow", width=6)
        table.add_column("cls", justify="center", style="magenta", width=3)
        table.add_column("culprit", style="white", width=11)
        table.add_column("strategy", style="blue", width=22)
        table.add_column("detail / source / section", style="white")
        table.add_column("action", style="green", width=20)

        for r in rows:
            label = r.label
            if r.is_frontmatter:
                label = f"{label}*"
            # Build the multi-line detail/source/section block.
            lines = []
            if r.detail:
                lines.append(r.detail)
            if r.source_file:
                src = r.source_file
                if r.source_line:
                    src = f"{src}:{r.source_line}"
                lines.append(f"[dim]→ {src}[/dim]")
            if r.section:
                lines.append(f"[dim]   in: {r.section}[/dim]")
            if not lines:
                lines.append(r.size_hint or "")
            detail_block = "\n".join(lines)
            table.add_row(
                label,
                str(r.sheet),
                f"{int(r.whitespace_frac * 100)}%",
                r.klass or "?",
                r.cause,
                r.layout_strategy or strategy_for(root, r),
                detail_block,
                r.action or r.fix_hint,
            )
        console.print(table)

    console.print()
    console.print(
        f"[dim]PDF:[/dim] {pdf_path}\n"
        f"[dim]Within each chapter, fix the LAST flagged page first — "
        f"front-to-back fixes shift downstream pages and invalidate "
        f"later diagnoses.[/dim]\n"
        f"[dim]Asterisk (*) after p. = roman-numeral label "
        f"(frontmatter/backmatter — usually intentional). "
        f"Use --skip-frontmatter to hide.[/dim]"
    )


def write_csv(root: Path, flagged: List[PageReport]) -> None:
    """Write flagged whitespace pages to stdout as CSV with strategy and suggested fix.

    Source paths become terminal hyperlinks when stdout is a TTY.
    """
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "chapter",
            "sheet",
            "label",
            "gap_pct",
            "pts",
            "culprit",
            "detail",
            "size_hint",
            "fix_hint",
            "is_frontmatter",
            "source_file",
            "source_line",
            "section",
            "next_page_starts_chapter",
            "class",
            "action",
            "layout_strategy",
            "suggested_fix",
        ]
    )
    for r in flagged:
        strategy = r.layout_strategy or strategy_for(root, r)
        writer.writerow(
            [
                r.chapter,
                r.sheet,
                r.label,
                int(r.whitespace_frac * 100),
                int(r.whitespace_pts),
                r.cause,
                r.detail,
                r.size_hint,
                r.fix_hint,
                int(r.is_frontmatter),
                clickable_source(r.source_file, root),
                r.source_line,
                r.section,
                int(r.next_page_starts_chapter),
                r.klass,
                r.action,
                strategy,
                suggest_fix(root, r),
            ]
        )
