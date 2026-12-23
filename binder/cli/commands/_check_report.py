"""What ``binder check`` prints: help, results, and how to rerun a check that failed."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

from rich.console import Console
from rich.markup import escape as _rich_escape
from rich.panel import Panel
from rich.table import Table

from binder.cli.commands._check_groups import DESCRIPTIONS, Groups
from binder.cli.commands._validation_targets import VOLUME_FLAGS
from binder.cli.core.catalog import get_check_catalog
from binder.cli.core.validation_types import ValidationRunResult

console = Console()


def print_check_help(groups: Groups) -> None:
    """Print a nicely formatted help for the check command."""
    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("Group", style="cyan", width=14)
    table.add_column("Scopes", style="yellow", width=38)
    table.add_column("Description", style="white", width=32)

    for group_name, checks in groups.items():
        # Show curated scopes plain; mark default=False ones with a dim asterisk
        # so the user knows they exist but require --all-scopes / --scope opt-in.
        parts = []
        for sc in checks:
            parts.append(sc.name if sc.default else f"{sc.name}*")
        table.add_row(group_name, ", ".join(parts), DESCRIPTIONS[group_name])
    table.add_row(
        "all", "(every group)", "Run every group's curated set; add --all-scopes for opt-in too"
    )
    table.add_row(
        "pre-commit", "(batched hooks)", "Single-process pre-commit runner with file-local scoping"
    )

    console.print(Panel(table, title="binder check <group> [--scope <name>]", border_style="cyan"))
    console.print("[dim]Examples:[/dim]")
    console.print(
        "  [cyan]./binder/binder check refs[/cyan]                [dim]# curated default scopes for refs[/dim]"
    )
    console.print(
        "  [cyan]./binder/binder check refs --scope citations[/cyan]  [dim]# one specific scope[/dim]"
    )
    console.print(
        "  [cyan]./binder/binder check refs --all-scopes[/cyan]   [dim]# every scope including opt-in (* in table)[/dim]"
    )
    console.print(
        "  [cyan]./binder/binder check figures --vol1[/cyan]      [dim]# default figure scopes, Vol I only[/dim]"
    )
    console.print(
        "  [cyan]./binder/binder check all[/cyan]                 [dim]# every group, default scopes[/dim]"
    )
    console.print(
        "  [cyan]./binder/binder check all --path <file> --json[/cyan] [dim]# machine-readable one-shot audit for LLMs[/dim]"
    )
    console.print(
        "  [cyan]./binder/binder check all --path <file> --plain[/cyan] [dim]# single-line compiler diagnostics (file:line:code)[/dim]"
    )
    console.print(
        "  [cyan]./binder/binder check <group> help[/cyan]        [dim]# per-group error codes + guidance[/dim]"
    )
    console.print(
        "[dim]An asterisk (*) marks a scope that is default=False — runnable via --scope or --all-scopes.[/dim]"
    )
    console.print()


def print_group_help(group: str, groups: Groups) -> None:
    """Dispatch to per-group help using the central CheckCatalog."""
    catalog = get_check_catalog()
    group_doc = catalog.get_group(group)
    if group_doc:
        _print_catalog_help(group_doc, groups)
        return

    # Generic fallback: list scopes, default flag, and the short note. The Default column is the contract pre-commit /
    # CI rely on.
    scopes = groups.get(group, [])
    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("Scope", style="yellow")
    table.add_column("Default", style="green", width=8)
    table.add_column("Note", style="white")
    for sc in scopes:
        table.add_row(
            sc.name,
            "yes" if sc.default else "opt-in",
            _rich_escape(sc.note) if sc.note else "",
        )
    console.print(Panel(table, title=f"binder check {group}", border_style="cyan"))
    console.print(
        f"[dim]Run [cyan]./binder/binder check {group}[/cyan] for the curated set "
        f"(Default = yes), [cyan]--scope <name>[/cyan] for one specific scope, "
        f"or [cyan]--all-scopes[/cyan] to include opt-in scopes.[/dim]"
    )
    console.print()


def _print_catalog_help(group_doc: Any, groups: Groups) -> None:
    """Render a standardized, rich-formatted help panel from a CheckGroupDoc catalog entry.

    Merges live Scope entries from ``groups`` so scopes
    not yet added to ``check_catalog.yaml`` are still listed with their
    ``default`` vs ``opt-in`` status.
    """
    live_scopes = groups.get(group_doc.group, [])
    catalog_by_name = {sc.name: sc for sc in group_doc.scopes}
    live_names = {sc.name for sc in live_scopes}

    if live_scopes or group_doc.scopes:
        scope_table = Table(show_header=True, header_style="bold cyan", box=None)
        scope_table.add_column("Scope", style="yellow", no_wrap=True)
        scope_table.add_column("Default", style="green", no_wrap=True)
        scope_table.add_column("When to run", style="white")
        scope_table.add_column("Cost", style="dim", no_wrap=True)
        scope_table.add_column("Key Invariant", style="dim")
        for live_sc in live_scopes:
            cat_sc = catalog_by_name.get(live_sc.name)
            default_label = "default" if live_sc.default else "opt-in"
            if cat_sc is not None:
                when = cat_sc.when
                cost = cat_sc.cost
                invariant = cat_sc.invariant
            else:
                when = (
                    "Every commit (pre-commit)"
                    if live_sc.default
                    else "Opt-in (--scope / --all-scopes)"
                )
                cost = "—"
                invariant = live_sc.note
            scope_table.add_row(
                _rich_escape(live_sc.name),
                default_label,
                _rich_escape(when),
                _rich_escape(cost),
                _rich_escape(invariant),
            )
        for cat_sc in group_doc.scopes:
            if cat_sc.name not in live_names:
                scope_table.add_row(
                    _rich_escape(cat_sc.name),
                    "—",
                    _rich_escape(cat_sc.when),
                    _rich_escape(cat_sc.cost),
                    _rich_escape(cat_sc.invariant),
                )
        console.print(
            Panel(
                scope_table,
                title=f"./binder/binder check {group_doc.group} — scopes",
                border_style="cyan",
            )
        )

    if group_doc.error_codes:
        code_table = Table(show_header=True, header_style="bold cyan", box=None)
        code_table.add_column("Code", style="red", width=30)
        code_table.add_column("Trigger", style="white", width=30)
        code_table.add_column("Fix at source", style="green", width=34)
        for err in group_doc.error_codes:
            code_table.add_row(
                _rich_escape(err.code),
                _rich_escape(err.trigger),
                _rich_escape(err.fix),
            )
        console.print(Panel(code_table, title="Error codes", border_style="red"))

    if group_doc.common_invocations:
        console.print("[bold]Common invocations:[/bold]")
        for cmd_str, desc in group_doc.common_invocations:
            if desc:
                console.print(f"  [cyan]{cmd_str:<50}[/cyan] [dim]{desc}[/dim]")
            else:
                console.print(f"  [cyan]{cmd_str}[/cyan]")

    if group_doc.deep_dive:
        console.print()
        console.print(f"[dim]Deep dive: {group_doc.deep_dive}[/dim]")
    console.print()


def fill_suggestions(runs: List[ValidationRunResult]) -> None:
    """Give issues that carry no suggestion the catalog's fix for their code."""
    if not any(not i.suggestion for run in runs for i in run.issues):
        return
    fixes = {
        err.code: err.fix
        for group in get_check_catalog().groups.values()
        for err in group.error_codes
        if err.fix
    }
    for run in runs:
        for issue in run.issues:
            if not issue.suggestion and issue.code in fixes:
                issue.suggestion = fixes[issue.code]


def print_rerun_hints(runs: List[ValidationRunResult], ns: argparse.Namespace) -> None:
    """Print the command that reruns each failing scope on its own."""
    target = ""
    if ns.path:
        target = f" --path {ns.path}"
    else:
        target = "".join(f" --{flag}" for flag in VOLUME_FLAGS if getattr(ns, flag, False))
    failing = [run for run in runs if not run.passed and run.group and run.scope]
    if not failing:
        return
    console.print("[dim]Rerun one check (add --json for every issue with its suggested fix):[/dim]")
    for run in failing:
        console.print(
            f"  [cyan]./binder/binder check {run.group} --scope {run.scope}{target}[/cyan]"
        )


def print_summary(
    summary: Dict[str, Any],
    verbose: bool = True,
    plain: bool = False,
    timing: bool = False,
) -> None:
    """Print check results as plain diagnostics or a rich summary.

    ``plain`` prints one ``file:line: SEVERITY: [code] message`` line per issue, adding context
    and suggestion lines when ``verbose``. When ``timing`` is True, prints a sorted
    (slowest-first) per-scope timing table even when all scopes pass. Otherwise prints a
    one-line summary on clean pass, or a summary table and up to 30 issues per failing run.
    """
    runs = summary["runs"]
    total = summary["total_issues"]

    if plain:
        for run in runs:
            for issue in run["issues"]:
                line = issue["line"]
                file = issue["file"]
                msg = issue["message"]
                code = issue.get("code", "")
                sev = issue["severity"]
                code_str = f" [{code}]" if code else ""
                print(f"{file}:{line}: {sev.upper()}:{code_str} {msg}")
                if verbose:
                    if issue.get("context"):
                        print(f"    source: {issue['context']}")
                    if issue.get("suggestion"):
                        print(f"    fix: {issue['suggestion']}")
        return

    if timing:
        timing_table = Table(show_header=True, header_style="bold cyan", box=None)
        timing_table.add_column("Scope", style="cyan")
        timing_table.add_column("Files", style="dim", justify="right")
        timing_table.add_column("Status", style="white")
        timing_table.add_column("Time (s)", style="yellow", justify="right")
        sorted_runs = sorted(runs, key=lambda r: r["elapsed_ms"], reverse=True)
        for run in sorted_runs:
            status_str = (
                "[yellow]NO-OP[/yellow]"
                if run["passed"] and run["files_checked"] == 0
                else "[green]PASS[/green]"
                if run["passed"]
                else "[red]FAIL[/red]"
            )
            timing_table.add_row(
                _rich_escape(run["name"]),
                str(run["files_checked"]),
                status_str,
                f"{run['elapsed_ms'] / 1000:.3f}",
            )
        total_ms = summary.get("total_elapsed_ms", sum(r["elapsed_ms"] for r in runs))
        total_files = sum(r["files_checked"] for r in runs)
        timing_table.add_row(
            "[bold]Total[/bold]",
            f"[bold]{total_files}[/bold]",
            "[green]PASS[/green]" if total == 0 else "[red]FAIL[/red]",
            f"[bold]{total_ms / 1000:.3f}[/bold]",
        )
        console.print(
            Panel(timing_table, title="Binder Check Timing (slowest first)", border_style="cyan")
        )
        if total == 0:
            return

    # On success with no empty scans, print one line so a caller can tell
    # "passed" from "ran nothing" (pre-commit hides it for passing hooks).
    # If any check scanned 0 files, show the table so NO-OPs are never hidden.
    has_noop = any(run["passed"] and run["files_checked"] == 0 for run in runs)
    if total == 0 and not has_noop:
        if verbose:
            files = sum(run["files_checked"] for run in runs)
            seconds = sum(run["elapsed_ms"] for run in runs) / 1000
            names = ", ".join(run["name"] for run in runs)
            console.print(
                f"[green]✓ {len(runs)} check(s) passed, {files} file-scan(s), "
                f"0 issues ({seconds:.1f}s): {_rich_escape(names)}[/green]"
            )
        return

    # Show the summary table when there are issues
    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("Check", style="cyan")
    table.add_column("Files", style="dim")
    table.add_column("Issues", style="yellow")
    table.add_column("Elapsed", style="dim")
    table.add_column("Status", style="white")
    for run in runs:
        table.add_row(
            run["name"],
            str(run["files_checked"]),
            str(run["issue_count"]),
            f"{run['elapsed_ms']}ms",
            # A check that scanned nothing is not a passing check. The
            # cross-volume-epub-refs scope reported PASS for weeks while
            # examining 0 files because its directory never resolved, and
            # two cross-volume refs reached the EPUB build behind it.
            # Surface that state distinctly instead of dressing it as PASS.
            (
                "[yellow]NO-OP[/yellow]"
                if run["passed"] and run["files_checked"] == 0
                else "[green]PASS[/green]"
                if run["passed"]
                else "[red]FAIL[/red]"
            ),
        )
    console.print(Panel(table, title="Binder Check Summary", border_style="cyan"))

    # Count errors vs warnings across all runs
    total_errors = 0
    total_warnings = 0
    for run in runs:
        for issue in run["issues"]:
            if issue["severity"] == "error":
                total_errors += 1
            else:
                total_warnings += 1

    for run in runs:
        if run["issue_count"] == 0:
            continue
        run_errors = sum(1 for i in run["issues"] if i["severity"] == "error")
        run_warnings = run["issue_count"] - run_errors
        parts = []
        if run_errors:
            parts.append(f"{run_errors} error(s)")
        if run_warnings:
            parts.append(f"{run_warnings} warning(s)")
        label = ", ".join(parts)
        color = "bold red" if run_errors else "bold yellow"
        console.print(f"[{color}]{run['name']}[/{color}] ({label})")
        for issue in run["issues"][:30]:
            line = issue["line"]
            file = issue["file"]
            msg = issue["message"]
            code = issue.get("code", "")
            sev = issue["severity"]
            sev_label = "ERROR" if sev == "error" else "WARN"
            sev_style = "red" if sev == "error" else "yellow"
            safe_file = _rich_escape(str(file))
            safe_msg = _rich_escape(str(msg))
            code_label = f" {_rich_escape(f'[{code}]')}" if code else ""
            console.print(
                f"  [{sev_style}]{sev_label}[/{sev_style}] {safe_file}:{line}{code_label} {safe_msg}"
            )
            if issue.get("context"):
                console.print(f"     [dim]source: {_rich_escape(str(issue['context']))}[/dim]")
            if issue.get("suggestion"):
                console.print(
                    f"     [dim cyan]fix: {_rich_escape(str(issue['suggestion']))}[/dim cyan]"
                )
        if run["issue_count"] > 30:
            console.print(
                f"  [dim]... {run['issue_count'] - 30} more "
                f"(--plain or --json lists them all)[/dim]"
            )
        console.print()

    parts = []
    if total_errors:
        parts.append(f"{total_errors} error(s)")
    if total_warnings:
        parts.append(f"{total_warnings} warning(s)")
    if parts:
        label = " and ".join(parts)
        console.print(f"[red]Validation failed with {label}.[/red]")


def print_status(as_json: bool, payload: Dict[str, Any], failed: bool) -> None:
    """Print a status payload as JSON, or print its message in red or green."""
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if failed:
        console.print(f"[red]{payload.get('message', 'Operation failed')}[/red]")
    else:
        console.print(f"[green]{payload.get('message', 'Operation succeeded')}[/green]")
