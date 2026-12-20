"""Reset generated/local CLI state to a clean baseline."""

from __future__ import annotations

import argparse
from typing import List

from rich.console import Console
from rich.markup import escape as _rich_escape
from rich.panel import Panel
from rich.table import Table

from binder.cli.core.cli_args import (
    add_volume_flags,
    parse_exit_ok,
    selected_volumes,
)

console = Console()


class ResetCommand:
    """Reset build YAML manifests after scoped builds."""

    FORMATS = ("html", "pdf", "epub")

    def __init__(self, build_command):
        """Keep the build command whose ``reset_build_config`` performs each reset."""
        self.build_command = build_command

    def run(self, args: List[str]) -> bool:
        """Parse ``binder reset`` arguments and reset the selected build config family.

        ``all`` resets HTML, PDF, and EPUB; without a volume flag all book
        volume configs are reset. Every format is attempted even after a failure.
        Returns False if any reset failed or on an argparse error (True for
        ``-h``/``--help``).
        """
        if not args or args[0] in ("help", "-h", "--help"):
            self._print_help()
            return True

        parser = argparse.ArgumentParser(
            prog="binder reset",
            description="Reset build YAML configs to their full-book state",
        )
        parser.add_argument(
            "target",
            choices=[*self.FORMATS, "all"],
            help="Build config family to reset",
        )
        book_dir = getattr(getattr(self.build_command, "config_manager", None), "book_dir", None)
        add_volume_flags(
            parser,
            book_dir=book_dir,
            include_all=True,
            help_template="Reset {label} config(s)",
        )

        try:
            ns = parser.parse_args(args)
        except SystemExit as exc:
            return parse_exit_ok(exc)

        vols = selected_volumes(ns, default_all=False, book_dir=book_dir)
        reset_all = (
            not vols
            or getattr(ns, "all_volumes", False)
            or getattr(ns, "volume", None) == "all"
        )
        formats = self.FORMATS if ns.target == "all" else (ns.target,)

        ok = True
        for fmt in formats:
            if reset_all:
                ok = self.build_command.reset_build_config(fmt, None) and ok
            else:
                for vol in vols:
                    ok = self.build_command.reset_build_config(fmt, vol) and ok
        return ok

    def _print_help(self) -> None:
        """Print the reset targets and usage examples."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Command", style="cyan", width=34)
        table.add_column("Description", style="white", width=44)
        table.add_row("reset html", "Reset all HTML YAML manifests")
        table.add_row("reset pdf --vol1", "Reset Volume I PDF YAML manifest")
        table.add_row("reset epub --vol2", "Reset Volume II EPUB YAML manifest")
        table.add_row("reset pdf --vol3", "Reset Volume III PDF YAML manifest")
        table.add_row("reset html --vol4", "Reset Volume IV HTML YAML manifest")
        table.add_row("reset all", "Reset HTML, PDF, and EPUB manifests")
        console.print(Panel(
            table,
            title=_rich_escape("binder reset <html|pdf|epub|all> [--vol1|--vol2|--vol3|--vol4|--all]"),
            border_style="cyan",
        ))
        console.print("[dim]Examples:[/dim]")
        console.print("  [cyan]./binder/binder reset pdf --vol1[/cyan]")
        console.print("  [cyan]./binder/binder reset html --vol2[/cyan]")
        console.print("  [cyan]./binder/binder reset pdf --vol3[/cyan]")
        console.print("  [cyan]./binder/binder reset html --vol4[/cyan]")
        console.print("  [cyan]./binder/binder reset all[/cyan]")
        console.print()
