"""
nbdev command for TinyTorch CLI: runs nbdev commands for notebook development.
"""

import subprocess
from ...core import timeouts
from argparse import ArgumentParser, Namespace
from rich.markup import escape
from rich.panel import Panel

from ..base import BaseCommand
from ...core.virtual_env_manager import resolve_venv_tool

class NbdevCommand(BaseCommand):
    @property
    def name(self) -> str:
        return "nbdev"

    @property
    def description(self) -> str:
        return "nbdev notebook development commands"

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--export", action="store_true", help="Export notebooks to Python package")
        parser.add_argument("--build-docs", action="store_true", help="Build documentation from notebooks")
        parser.add_argument("--test", action="store_true", help="Run notebook tests")
        parser.add_argument("--clean", action="store_true", help="Clean notebook outputs")
        parser.add_argument("--all", action="store_true", help="Export all modules (use with --export)")
        parser.add_argument("module", nargs="?", help="Export specific module (use with --export)")

    def run(self, args: Namespace) -> int:
        console = self.console

        console.print(Panel("📓 nbdev Notebook Development",
                           title="Notebook Tools", border_style="bright_cyan"))

        if args.export:
            # Use the export command logic
            from ..dev.export import DevExportCommand
            export_cmd = DevExportCommand(self.config)
            export_args = ArgumentParser()
            export_cmd.add_arguments(export_args)

            # Build the arguments for export command
            export_arg_list = []
            if args.all:
                export_arg_list.append("--all")
            elif args.module:
                export_arg_list.append(args.module)

            export_args = export_args.parse_args(export_arg_list)
            return export_cmd.run(export_args)

        elif args.build_docs:
            console.print("📚 Building documentation from notebooks...")
            return self._run_nbdev_tool("nbdev-docs", "Docs", console, "TEST")

        elif args.test:
            console.print("🧪 Running notebook tests...")
            return self._run_nbdev_tool("nbdev-test", "Test", console, "TEST")

        elif args.clean:
            console.print("🧹 Cleaning notebook outputs...")
            return self._run_nbdev_tool("nbdev-clean", "Clean", console, "CONVERT")

        else:
            console.print(Panel("[yellow]⚠️  No nbdev action specified. Use --export, --build-docs, --test, or --clean[/yellow]",
                              title="No Action", border_style="yellow"))
            return 1

    def _run_nbdev_tool(self, command: str, label: str, console, timeout_kind: str) -> int:
        """Run one of nbdev's own CLI tools (nbdev-docs, nbdev-test, nbdev-clean).

        nbdev 3.x registers these console scripts with hyphens
        (nbdev-docs, not nbdev_docs); calling the underscore form raises
        FileNotFoundError since it has never existed under that name.

        ``timeout_kind`` picks the budget from tito/core/timeouts.py: nbdev-test
        executes every notebook and nbdev-docs renders the whole site, so both
        get the TEST budget rather than the one-module CONVERT budget.
        """
        tool_path = resolve_venv_tool(command)
        limit = timeouts.timeout_for(timeout_kind)
        try:
            result = subprocess.run(
                [tool_path], capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=limit
            )
        except subprocess.TimeoutExpired:
            console.print(f"[red]❌ {label} did not finish within {limit}s and was stopped.[/red]")
            console.print(f"[dim]Try again, or raise the limit: TITO_TIMEOUT_{timeout_kind}={limit * 2}[/dim]")
            return 1
        except FileNotFoundError:
            console.print(Panel(
                f"[red]❌ '{command}' not found at '{tool_path}' and not on PATH.[/red]\n\n"
                "Activate your virtual environment, or install nbdev:\n"
                "  [cyan]pip install nbdev[/cyan]",
                title=f"{label} Error", border_style="red"
            ))
            return 1

        if result.returncode == 0:
            console.print(Panel(f"[green]✅ {label} succeeded![/green]",
                              title=f"{label} Success", border_style="green"))
        else:
            console.print(Panel(f"[red]❌ {label} failed: {escape(str(result.stderr))}[/red]",
                              title=f"{label} Error", border_style="red"))
        return result.returncode
