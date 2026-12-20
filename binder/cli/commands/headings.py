"""
``binder headings`` — Heading-case enforcement for MIT Press style.

Enforces the H1/H2 headline-case + H3+ sentence-case policy documented in
the project prose style guide §10.3.1. Preserves ten documented exceptions:
acronyms, hyphenated-acronym compounds, digit-letter models (70B, 3D),
single-letter labels (Archetype A, N-models, S-curve), slash acronyms
(I/O, A/B, M/G/c/K), CamelCase product names (ResNet, FlashAttention),
lowercase-first API names (torch.compile, nn.Module), math spans
($B$, $\\alpha$-$\\beta$), named laws (Amdahl's Law, Young-Daly law),
and legislation (EU AI Act). Compound proper nouns (MLPerf Inference,
Oura Ring, Tensor Cores) are preserved phrase-level.

Subcommands:
    check    — Validate headings; exit 1 on any violation.
    dry-run  — Preview what apply would change across the whole book.
    apply    — Rewrite headings in place to sentence-case compliance.

This module owns the full implementation — no subprocess, no external
script. Invoked from:
    - ``./binder/binder headings {check,dry-run,apply}`` (CLI)
    - ``validate.py:_run_heading_case`` (imports ``find_violations``
      and emits ``ValidationIssue`` objects for the rich check table)
    - Pre-commit: ``./binder/binder check headers`` (includes ``ids`` + ``case`` scopes)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

try:
    from ..core.cli_args import add_volume_flags, parse_exit_ok, selected_volumes
    from ..core.heading_case import (
        ACRONYMS as ACRONYMS,
        COMPOUND_NAMES as COMPOUND_NAMES,
        CONCEPT_TERMS_LOWER as CONCEPT_TERMS_LOWER,
        DAM_AXES as DAM_AXES,
        HEADING_RE as HEADING_RE,
        SKIP_CALLOUT_TITLES as SKIP_CALLOUT_TITLES,
        SKIP_HEADINGS as SKIP_HEADINGS,
        SKIP_TITLES as SKIP_TITLES,
        TOKEN_RE as TOKEN_RE,
        Violation as Violation,
        _load_rules as _load_rules,
        _process_file as _process_file,
        _strip_ignore as _strip_ignore,
        apply_fixes as apply_fixes,
        find_violations as find_violations,
        is_exempt_callout_title as is_exempt_callout_title,
        is_exempt_heading as is_exempt_heading,
        transform_sentence_case as transform_sentence_case,
    )
    from ..core.qmd import iter_qmd_files
except ImportError:
    try:
        from core.cli_args import add_volume_flags, parse_exit_ok, selected_volumes
        from core.heading_case import (
            ACRONYMS as ACRONYMS,
            COMPOUND_NAMES as COMPOUND_NAMES,
            CONCEPT_TERMS_LOWER as CONCEPT_TERMS_LOWER,
            DAM_AXES as DAM_AXES,
            HEADING_RE as HEADING_RE,
            SKIP_CALLOUT_TITLES as SKIP_CALLOUT_TITLES,
            SKIP_HEADINGS as SKIP_HEADINGS,
            SKIP_TITLES as SKIP_TITLES,
            TOKEN_RE as TOKEN_RE,
            Violation as Violation,
            _load_rules as _load_rules,
            _process_file as _process_file,
            _strip_ignore as _strip_ignore,
            apply_fixes as apply_fixes,
            find_violations as find_violations,
            is_exempt_callout_title as is_exempt_callout_title,
            is_exempt_heading as is_exempt_heading,
            transform_sentence_case as transform_sentence_case,
        )
        from core.qmd import iter_qmd_files
    except ImportError:
        try:
            from cli.core.cli_args import add_volume_flags, parse_exit_ok, selected_volumes
            from cli.core.heading_case import (
                ACRONYMS as ACRONYMS,
                COMPOUND_NAMES as COMPOUND_NAMES,
                CONCEPT_TERMS_LOWER as CONCEPT_TERMS_LOWER,
                DAM_AXES as DAM_AXES,
                HEADING_RE as HEADING_RE,
                SKIP_CALLOUT_TITLES as SKIP_CALLOUT_TITLES,
                SKIP_HEADINGS as SKIP_HEADINGS,
                SKIP_TITLES as SKIP_TITLES,
                TOKEN_RE as TOKEN_RE,
                Violation as Violation,
                _load_rules as _load_rules,
                _process_file as _process_file,
                _strip_ignore as _strip_ignore,
                apply_fixes as apply_fixes,
                find_violations as find_violations,
                is_exempt_callout_title as is_exempt_callout_title,
                is_exempt_heading as is_exempt_heading,
                transform_sentence_case as transform_sentence_case,
            )
            from cli.core.qmd import iter_qmd_files
        except ImportError:
            from binder.cli.core.cli_args import add_volume_flags, parse_exit_ok, selected_volumes
            from binder.cli.core.heading_case import (
                ACRONYMS as ACRONYMS,
                COMPOUND_NAMES as COMPOUND_NAMES,
                CONCEPT_TERMS_LOWER as CONCEPT_TERMS_LOWER,
                DAM_AXES as DAM_AXES,
                HEADING_RE as HEADING_RE,
                SKIP_CALLOUT_TITLES as SKIP_CALLOUT_TITLES,
                SKIP_HEADINGS as SKIP_HEADINGS,
                SKIP_TITLES as SKIP_TITLES,
                TOKEN_RE as TOKEN_RE,
                Violation as Violation,
                _load_rules as _load_rules,
                _process_file as _process_file,
                _strip_ignore as _strip_ignore,
                apply_fixes as apply_fixes,
                find_violations as find_violations,
                is_exempt_callout_title as is_exempt_callout_title,
                is_exempt_heading as is_exempt_heading,
                transform_sentence_case as transform_sentence_case,
            )
            from binder.cli.core.qmd import iter_qmd_files

console = Console()


# ─── CLI: HeadingsCommand ────────────────────────────────────────────────────

class HeadingsCommand:
    """Native ``binder headings`` command group."""

    def __init__(self, config_manager, chapter_discovery):
        """Store the shared config manager and chapter discovery helpers."""
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self, args: List[str]) -> bool:
        """Parse ``binder headings`` arguments and dispatch to check, dry-run, or apply.

        With no subcommand (or ``help``) prints help and returns True. Returns
        False on an argparse error (True for ``-h``/``--help``) or when
        ``check`` finds violations.
        """
        if args == ["help"]:
            self._print_help()
            return True

        parser = argparse.ArgumentParser(
            prog="binder headings",
            description="Heading-case enforcement (MIT Press §10.3.1)",
        )
        parser.add_argument(
            "subcommand",
            nargs="?",
            choices=["check", "dry-run", "apply"],
            help="Subcommand to run",
        )
        parser.add_argument("--path", default=None, help="File or directory")
        book_dir = getattr(self.config_manager, "book_dir", None)
        add_volume_flags(parser, book_dir=book_dir, include_all=True)

        try:
            ns = parser.parse_args(args)
        except SystemExit as exc:
            return parse_exit_ok(exc)

        if not ns.subcommand:
            self._print_help()
            return True

        if ns.path and not Path(ns.path).exists():
            # Falling back to the whole book here would let a mistyped
            # `headings apply --path` rewrite every chapter.
            console.print(f"[red]❌ --path not found: {ns.path}[/red]")
            return False
        vols = selected_volumes(ns, default_all=False, book_dir=book_dir)
        files = self._resolve_files(ns.path, ns.vol1, ns.vol2, volumes=vols)

        if ns.subcommand == "check":
            return self._run_check(files)
        if ns.subcommand == "dry-run":
            return self._run_dry_run(files)
        if ns.subcommand == "apply":
            return self._run_apply(files)
        return False

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------

    def _print_help(self) -> None:
        """Print the subcommand table, usage examples, and the style-guide reference."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Subcommand", style="cyan", width=14)
        table.add_column("Description", style="white", width=60)
        table.add_row("check", "Validate headings; exit 1 on any violation")
        table.add_row("dry-run", "Preview changes across the whole book")
        table.add_row("apply", "Rewrite headings in place to compliance")
        console.print(Panel(table, title="binder headings <subcommand>", border_style="cyan"))
        console.print("[dim]Examples:[/dim]")
        console.print("  [cyan]./binder/binder headings check[/cyan]")
        console.print("  [cyan]./binder/binder headings dry-run[/cyan]")
        console.print("  [cyan]./binder/binder headings apply[/cyan]")
        console.print()
        console.print("[dim]Rule reference: the project prose style guide §10.3.1[/dim]")
        console.print()

    # ------------------------------------------------------------------
    # File resolution
    # ------------------------------------------------------------------

    def _resolve_files(
        self,
        path: Optional[str],
        vol1: bool = False,
        vol2: bool = False,
        *,
        volumes: Optional[Iterable[str]] = None,
    ) -> List[str]:
        """Return the sorted ``.qmd`` files to process, skipping generated trees.

        An existing ``--path`` file or directory wins (``run`` rejects one
        that does not exist). Otherwise collects ``.qmd`` files for the
        selected volume(s) (or the whole book) under the book directory via
        ``iter_qmd_files``.
        """
        if path:
            p = Path(path)
            if p.is_file():
                return [str(p)]
            if p.is_dir():
                return [str(f) for f in iter_qmd_files(p)]
        book_dir = self.config_manager.book_dir
        if volumes is not None:
            chosen = list(volumes)
        else:
            chosen = [vol for vol, flag in (("vol1", vol1), ("vol2", vol2)) if flag]
        roots = [book_dir / vol for vol in chosen] if chosen else [book_dir]
        out: List[Path] = []
        seen: set[Path] = set()
        for root in roots:
            for f in iter_qmd_files(root):
                if f not in seen:
                    seen.add(f)
                    out.append(f)
        return sorted(str(f) for f in out)

    # ------------------------------------------------------------------
    # Subcommand runners
    # ------------------------------------------------------------------

    def _run_check(self, files: List[str]) -> bool:
        """Validate; return True on pass, False on fail. Prints diagnostic on fail."""
        violations = find_violations(files)
        if not violations:
            console.print(f"[green]✓ headings: {len(files)} file(s) checked, no heading-case violations[/green]")
            return True
        # Group by file
        by_file: dict = {}
        for v in violations:
            by_file.setdefault(v.path, []).append(v)
        console.print(
            f"\n[red]❌ Heading-case violations detected: {len(violations)} "
            f"heading(s) in {len(by_file)} file(s).[/red]"
        )
        console.print(
            "   The MIT Press style requires: H1/H2 headline case; H3+ sentence case."
        )
        console.print(
            "   See [cyan]the project prose style guide §10.3.1[/cyan] for the rule + exceptions.\n"
        )
        for fpath, viols in by_file.items():
            short = fpath.replace("books/", "")
            console.print(f"  [bold]{short}[/bold]")
            for v in viols:
                console.print(f"    L{v.line}")
                console.print(f"      [dim]current:[/dim]  {v.current[:140]}")
                console.print(f"      [dim]expected:[/dim] {v.expected[:140]}")
        console.print("\n   [cyan]Fix:[/cyan] ./binder/binder headings apply")
        console.print("   Or manually edit the headings to match the expected form.\n")
        return False

    def _run_dry_run(self, files: List[str]) -> bool:
        """Print the heading changes ``apply`` would make, grouped by file; always returns True."""
        violations = find_violations(files)
        if not violations:
            console.print("[green]✓ DRY RUN — no changes needed. 0 violations.[/green]")
            return True
        by_file: dict = {}
        for v in violations:
            by_file.setdefault(v.path, []).append(v)
        console.print(
            f"[yellow]DRY RUN — would change {len(violations)} heading(s) "
            f"across {len(by_file)} file(s).[/yellow]\n"
        )
        for fpath, viols in by_file.items():
            short = fpath.replace("books/", "")
            console.print(f"\n[bold]== {short} ({len(viols)} changes) ==[/bold]")
            for v in viols:
                console.print(f"  L{v.line}")
                console.print(f"    [red]-[/red] {v.current[:140]}")
                console.print(f"    [green]+[/green] {v.expected[:140]}")
        console.print()
        return True  # dry-run is informational; always returns success

    def _run_apply(self, files: List[str]) -> bool:
        """Rewrite H3+ heading violations in place, print change counts, and return True."""
        files_changed, total_changes = apply_fixes(files)
        console.print(
            f"[green]APPLIED — changed {total_changes} heading(s) "
            f"across {files_changed} file(s).[/green]"
        )
        return True
