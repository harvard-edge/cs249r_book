"""Combine the gap and margin findings of a volume into one ordered list of repairs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from binder.cli.layout import margin_geometry_report, whitespace
from binder.cli.layout.whitespace import PageReport

console = Console()


def build_plan(
    root: Path,
    volume: str,
    pdf_path: Path,
    whitespace_rows: List[PageReport],
    margin_rows: List[Dict[str, Any]],
    pages_scanned: int,
    page_count: int,
) -> Dict[str, Any]:
    """Build the strategy-routed auto-layout plan from whitespace and margin findings.

    Whitespace rows become ``1-main-flow`` items and margin-geometry rows become
    ``2-margin-calibration`` items, each with a strategy, confidence, automatable flag, and
    suggested fix. Margin items are deferred while any main-flow item has a strategy other than
    ``accept-*``, and an item is ``ready`` only when it is automatable, high confidence, and not
    deferred. Items sort by phase, chapter, descending sheet, and channel. Returns a
    JSON-serializable dict with the volume, PDF path, page counts, workflow state including
    ``next_phase``, the items, and aggregate counts.
    """
    main_items: List[Dict[str, Any]] = []
    for r in whitespace_rows:
        strategy = r.layout_strategy or whitespace.strategy_for(root, r)
        confidence = _page_confidence(strategy, r)
        automatable = _page_automatable(strategy, r)
        item = {
            "phase": "1-main-flow",
            "channel": "main-flow",
            "strategy": strategy,
            "confidence": confidence,
            "automatable": automatable,
            "deferred": False,
            "ready": automatable and confidence == "high",
            "chapter": r.chapter,
            "sheet": r.sheet,
            "label": r.label,
            "gap_pct": int(r.whitespace_frac * 100),
            "pts": int(r.whitespace_pts),
            "culprit": r.cause,
            "detail": r.detail,
            "source_file": r.source_file,
            "source_line": r.source_line,
            "section": r.section,
            "suggested_fix": whitespace.suggest_fix(root, r),
        }
        main_items.append(item)

    active_main_flow = any(
        item["channel"] == "main-flow" and not str(item["strategy"]).startswith("accept-")
        for item in main_items
    )

    margin_items: List[Dict[str, Any]] = []
    for row in margin_rows:
        f = row["finding"]
        strategy = margin_geometry_report.strategy_for(root, row)
        confidence = _margin_confidence(strategy, row)
        automatable = strategy in {"margin-offset", "margin-vspace"}
        deferred = active_main_flow
        margin_items.append(
            {
                "phase": "2-margin-calibration",
                "channel": "margin-geometry",
                "strategy": strategy,
                "confidence": confidence,
                "automatable": automatable,
                "deferred": deferred,
                "ready": automatable and confidence == "high" and not deferred,
                "chapter": row["chapter"],
                "sheet": f.page,
                "label": row["label"],
                "issue": f.issue,
                "side": f.side,
                "detail": f.detail,
                "source_file": row["source_file"],
                "source_line": row["source_line"],
                "section": row["section"],
                "snippet": f.snippet,
                "suggested_fix": margin_geometry_report.suggest_fix(root, row),
            }
        )

    items = main_items + margin_items
    items.sort(
        key=lambda x: (
            x["phase"],
            x["chapter"],
            -int(x["sheet"]),
            x["channel"],
        )
    )
    next_phase = "clean"
    if active_main_flow:
        next_phase = "1-main-flow"
    elif margin_items:
        next_phase = "2-margin-calibration"
    return {
        "volume": volume,
        "pdf": str(pdf_path),
        "pages_scanned": pages_scanned,
        "page_count": page_count,
        "workflow": {
            "phase_order": [
                "1-main-flow",
                "2-margin-calibration",
            ],
            "next_phase": next_phase,
            "margin_deferred_until_main_flow_clean": active_main_flow,
        },
        "items": items,
        "counts": {
            "total": len(items),
            "by_phase": dict(Counter(i["phase"] for i in items)),
            "by_channel": dict(Counter(i["channel"] for i in items)),
            "by_strategy": dict(Counter(i["strategy"] for i in items)),
            "automatable": sum(1 for i in items if i["automatable"]),
            "ready": sum(1 for i in items if i["ready"]),
            "deferred": sum(1 for i in items if i["deferred"]),
        },
    }


def print_plan(plan: Dict[str, Any]) -> None:
    """Print the auto-layout plan as a clean panel, or a summary panel and item table.

    The table lists up to 80 items with phase, channel, strategy, sheet, confidence, a
    ready/deferred/review state, and the source location with its suggested fix.
    """
    items = plan["items"]
    counts = plan["counts"]
    if not items:
        console.print(
            Panel(
                f"No layout findings across {plan['pages_scanned']} scanned pages.",
                title="✅ Auto Layout Plan Clean",
                border_style="green",
            )
        )
        return

    strategy_summary = ", ".join(
        f"{n}× {name}" for name, n in Counter(item["strategy"] for item in items).most_common()
    )
    channel_summary = ", ".join(
        f"{n}× {name}" for name, n in Counter(item["channel"] for item in items).most_common()
    )
    phase_summary = ", ".join(
        f"{n}× {name}" for name, n in Counter(item["phase"] for item in items).most_common()
    )
    console.print(
        Panel(
            "\n".join(
                [
                    f"PDF: {plan['pdf']}",
                    f"Findings: {counts['total']} "
                    f"({counts['ready']} ready now, {counts['deferred']} deferred)",
                    f"Next phase: {plan['workflow']['next_phase']}",
                    f"Phases: {phase_summary}",
                    f"Channels: {channel_summary}",
                    f"Strategies: {strategy_summary}",
                ]
            ),
            title="Auto Layout Plan",
            border_style="yellow",
        )
    )

    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("phase", style="white", width=20)
    table.add_column("channel", style="cyan", width=15)
    table.add_column("strategy", style="blue", width=24)
    table.add_column("sheet", justify="right", width=6)
    table.add_column("confidence", style="magenta", width=10)
    table.add_column("state", style="yellow", width=9)
    table.add_column("source / fix", overflow="fold")
    for item in items[:80]:
        src = item.get("source_file") or "?"
        if item.get("source_line"):
            src = f"{src}:{item['source_line']}"
        fix = item.get("suggested_fix") or ""
        if item["deferred"]:
            state = "deferred"
        elif item["ready"]:
            state = "ready"
        else:
            state = "review"
        table.add_row(
            item["phase"],
            item["channel"],
            item["strategy"],
            str(item["sheet"]),
            item["confidence"],
            state,
            f"{src}\n[dim]{fix}[/dim]",
        )
    console.print(table)
    if len(items) > 80:
        console.print(f"[dim]...and {len(items) - 80} more findings[/dim]")


def _page_confidence(strategy: str, report: PageReport) -> str:
    """Return high, medium, or low confidence for a main-flow strategy.

    ``callout-tcbbreak`` with a known source file and line and every ``accept-*`` strategy are
    high, the source-flow strategies are medium, and anything else is low.
    """
    if strategy == "callout-tcbbreak" and report.source_file and report.source_line:
        return "high"
    if strategy in {
        "table-source-flow",
        "figure-source-flow",
        "paragraph-source-flow",
        "source-flow-callout-adjacent",
    }:
        return "medium"
    if strategy.startswith("accept-"):
        return "high"
    return "low"


def _page_automatable(strategy: str, report: PageReport) -> bool:
    """True only for ``callout-tcbbreak`` findings that have a source file and line."""
    return strategy == "callout-tcbbreak" and bool(report.source_file) and report.source_line > 0


def _margin_confidence(
    strategy: str,
    row: Dict[str, Any],
) -> str:
    """Return high, medium, or low confidence for a margin-geometry strategy.

    ``margin-offset`` and ``margin-vspace`` are high with a source file and line and medium
    without, ``margin-stack-solve`` is medium, and anything else is low.
    """
    if strategy in {"margin-offset", "margin-vspace"}:
        return "high" if row.get("source_file") and row.get("source_line") else "medium"
    if strategy == "margin-stack-solve":
        return "medium"
    return "low"
