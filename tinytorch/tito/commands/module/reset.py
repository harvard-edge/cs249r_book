"""
Module Reset Command for TinyTorch CLI.

Simple reset functionality:
- Reset a specific module to pristine state (recreate notebook from src/)
- Reset all modules (fresh install)
"""

import json
import shutil
from argparse import ArgumentParser, Namespace
from datetime import datetime
from typing import Optional

from rich.panel import Panel
from rich.table import Table

from ..base import BaseCommand
from ..export_utils import convert_py_to_notebook
from ...core.modules import (
    curriculum_mapping, get_module_mapping, normalize_module_number, restore_sources_hint,
    student_notebook_path,
)
from ...core.progress import empty_progress, module_id, read_progress, save_progress


class ModuleResetCommand(BaseCommand):
    """Command to reset a module to clean state."""

    @property
    def name(self) -> str:
        return "reset"

    @property
    def description(self) -> str:
        return "Reset module to clean state"

    def add_arguments(self, parser: ArgumentParser) -> None:
        """Add reset command arguments."""
        parser.add_argument(
            "module_number", nargs="?", default=None,
            help="Module number to reset (01, 02, etc.)"
        )
        parser.add_argument(
            "--all",
            action="store_true",
            help="Reset ALL modules to pristine state",
        )
        parser.add_argument(
            "--force",
            action="store_true",
            help="Skip confirmation prompts"
        )
        parser.add_argument(
            "--exercise", "--assignment",
            action="store_true",
            dest="exercise",
            help="Reset to student exercise notebook with implementation stubs",
        )

    def _prompt_for_module(self) -> Optional[str]:
        """Prompt user to select a module to reset."""
        console = self.console
        module_mapping = get_module_mapping()

        console.print()
        console.print("[bold cyan]Which module do you want to reset?[/bold cyan]")
        console.print()

        # Show available modules
        table = Table(show_header=True, header_style="bold")
        table.add_column("#", style="cyan", width=4)
        table.add_column("Module", style="bold")

        for num, name in sorted(module_mapping.items()):
            table.add_row(num, name)

        console.print(table)
        console.print()

        try:
            response = input("Enter module number (or 'q' to cancel): ").strip()
            if response.lower() in ['q', 'quit', 'cancel', '']:
                return None
            return response
        except (KeyboardInterrupt, EOFError):
            console.print()
            return None

    def _confirm_reset(self, message: str) -> bool:
        """Ask user for confirmation."""
        console = self.console
        console.print()
        console.print(Panel(
            f"[yellow]{message}[/yellow]",
            title="Warning",
            border_style="yellow"
        ))
        console.print()

        try:
            response = input("Are you sure? (y/N): ").strip().lower()
            return response in ['y', 'yes']
        except (KeyboardInterrupt, EOFError):
            console.print()
            return False

    def _back_up_notebook(self, module_name: str) -> bool:
        """Copy the student's notebook aside before a reset overwrites it. False if that failed.

        The copy (tensor.ipynb.backup-<time>) sits next to the notebook; it doesn't end
        in .ipynb, so nothing that looks for the module's notebook picks it up. A
        second reset in the same second gets -2, -3, ... rather than overwriting it.
        """
        notebook = student_notebook_path(self.config.project_root, module_name)
        if not notebook.exists():
            return True
        stem = f"{notebook.name}.backup-{datetime.now():%Y%m%d-%H%M%S}"
        backup, n = notebook.with_name(stem), 1
        while backup.exists():
            n += 1
            backup = notebook.with_name(f"{stem}-{n}")
        try:
            shutil.copy2(notebook, backup)
        except OSError as e:
            self.console.print(f"[red]❌ Could not back up {notebook.name} ({e}); nothing was reset.[/red]")
            return False
        rel = backup.relative_to(self.config.project_root).as_posix()
        self.console.print(f"[dim]💾 Your previous notebook is kept as {rel}[/dim]")
        return True

    def _reset_single_module(self, module_number: str, exercise: bool = False) -> int:
        """Reset a single module by recreating notebook from src/."""
        console = self.console
        module_mapping = curriculum_mapping()  # a missing src/ folder is reported below, by name

        normalized = normalize_module_number(module_number)
        if normalized not in module_mapping:
            console.print(f"[red]Invalid module number: {module_number}[/red]")
            console.print(f"Available modules: 01-{max(curriculum_mapping())}")
            return 1

        module_name = module_mapping[normalized]

        # Check if source exists
        src_path = self.config.project_root / "src" / module_name
        if not src_path.exists():
            console.print(f"[red]Source not found: src/{module_name}[/red]")
            return 1

        console.print()
        console.print(f"[cyan]Resetting module {normalized}: {module_name}[/cyan]")
        console.print()
        if not self._back_up_notebook(module_name):
            return 1

        # Convert src/ to notebook in modules/
        tier = "student" if exercise else None
        success = convert_py_to_notebook(
            src_path, self.venv_path, console,
            release_tier=tier, project_root=self.config.project_root,
        )

        if success:
            # Update progress tracking (remove from completed)
            if not self._update_progress_tracking(normalized, module_name):
                console.print(f"[red]❌ Module {normalized}'s notebook was recreated, but its progress "
                              "record could not be updated.[/red]")
                console.print("💡 Check that you can write to the .tito/ folder, then run this again.")
                return 1

            console.print()
            console.print(
                Panel(
                    f"[bold green]✅ Module {normalized} reset successfully![/bold green]\n\n"
                    f"The notebook has been recreated from source.\n\n"
                    f"[bold]Next steps:[/bold]\n"
                    f"  • [dim]tito module start {normalized}[/dim] - Begin working\n"
                    f"  • [dim]tito module view {normalized}[/dim] - Open the notebook",
                    title="Reset Complete",
                    border_style="green",
                )
            )
            return 0
        else:
            console.print(f"[red]Failed to reset module {module_name}[/red]")
            return 1

    def _reset_all_modules(self, exercise: bool = False) -> int:
        """Reset all modules to pristine state."""
        console = self.console
        modules = list(curriculum_mapping().values())
        tier = "student" if exercise else None

        console.print()
        console.print(
            Panel(
                f"[bold red]⚠️  RESET ALL MODULES[/bold red]\n\n"
                f"This will:\n"
                f"  • Reset ALL {len(modules)} modules to pristine state\n"
                f"  • Clear all progress tracking\n"
                f"  • Recreate all notebooks from source\n\n"
                f"[dim]This is like a fresh install.[/dim]",
                title="Warning",
                border_style="red",
            )
        )

        # Every module's source must be there: resetting the rest and clearing
        # progress would leave a module recorded nowhere but still edited.
        missing = [name for name in modules if not (self.config.project_root / "src" / name).is_dir()]
        if missing:
            console.print(f"[red]❌ Module sources are missing ({', '.join('src/' + m for m in missing)}); "
                          "nothing was reset.[/red]")
            console.print(f"💡 Restore them: {restore_sources_hint(missing)}, then run this again.")
            return 1

        # Back up every notebook before touching any: a failed copy stops the
        # reset with nothing changed (only harmless extra backups).
        for module_name in modules:
            if not self._back_up_notebook(module_name):
                return 1

        reset_count = 0
        failed_modules = []

        for module_name in modules:
            console.print(f"[cyan]Resetting {module_name}...[/cyan]")
            src_path = self.config.project_root / "src" / module_name
            success = convert_py_to_notebook(
                src_path, self.venv_path, console,
                release_tier=tier, project_root=self.config.project_root,
            )
            if success:
                console.print(f"[green]  ✓ {module_name} reset[/green]")
                reset_count += 1
            else:
                console.print(f"[red]  ✗ {module_name} failed[/red]")
                failed_modules.append(module_name)

        console.print()
        if failed_modules:
            # Progress is kept: it still describes the modules that were not reset.
            console.print(
                Panel(
                    f"[yellow]⚠ Partial reset: your progress was not cleared[/yellow]\n\n"
                    f"Reset: {reset_count} modules\n"
                    f"Failed: {len(failed_modules)} modules\n\n"
                    f"[dim]Failed: {', '.join(failed_modules)}[/dim]\n"
                    f"Fix the error above, then run tito module reset --all again.",
                    title="Reset Complete (with errors)",
                    border_style="yellow",
                )
            )
            return 1

        console.print("[cyan]Clearing progress tracking...[/cyan]")
        if not self._clear_all_progress():
            console.print("[red]  ✗ Could not clear progress; check that you can write to .tito/[/red]")
            return 1
        console.print("[green]  ✓ Progress cleared[/green]")
        console.print()
        console.print(
            Panel(
                f"[bold green]✅ All {reset_count} modules reset![/bold green]\n\n"
                f"You now have a fresh TinyTorch install.\n\n"
                f"[bold]Next steps:[/bold]\n"
                f"  • [dim]tito module start 01[/dim] - Begin your journey\n"
                f"  • [dim]tito module status[/dim] - Check status",
                title="Fresh Install State",
                border_style="green",
            )
        )
        return 0

    def _update_progress_tracking(self, module_number: str, module_name: str) -> bool:
        """Remove the module from the started and completed lists. False if the record wasn't updated."""
        root = self.config.project_root
        record, problem = read_progress(root)
        if problem:  # don't overwrite a record we could not read
            self.console.print(f"[yellow]⚠️  {problem}[/yellow]")
            return False
        mid = module_id(module_number)
        for key in ("started_modules", "completed_modules"):
            record[key] = [m for m in record[key] if m != mid]
        for key in ("last_worked", "last_completed"):  # else resume/next step point at it
            if record.get(key) == mid:
                record[key] = None
        return save_progress(root, record, self.console)

    def _clear_all_progress(self) -> bool:
        """Empty the progress record and the milestone ledger. False if either couldn't be written."""
        root = self.config.project_root
        if not save_progress(root, empty_progress(), self.console):
            return False
        try:
            (root / ".tito" / "milestones.json").write_text(json.dumps({
                "version": "1.0",
                "completed_milestones": [],
                "completion_dates": {}
            }, indent=2), encoding='utf-8')
        except OSError as e:
            self.console.print(f"[red]❌ Could not reset .tito/milestones.json: {e}[/red]")
            return False
        return True

    def run(self, args: Namespace) -> int:
        """Execute the reset command."""
        console = self.console
        exercise = getattr(args, 'exercise', False)

        # Handle --all (reset all modules)
        if getattr(args, 'all', False):
            if not args.force:
                if not self._confirm_reset("This will reset ALL modules and clear all progress.\n"
                                       "Each current notebook is kept as a backup next to it."):
                    console.print("[cyan]Reset cancelled.[/cyan]")
                    return 0
            return self._reset_all_modules(exercise=exercise)

        # Get module number (prompt if not provided)
        module_number = args.module_number
        if not module_number:
            module_number = self._prompt_for_module()
            if not module_number:
                console.print("[cyan]Reset cancelled.[/cyan]")
                return 0

        # Validate module
        module_mapping = curriculum_mapping()
        normalized = normalize_module_number(module_number)

        if normalized not in module_mapping:
            console.print(f"[red]Invalid module number: {module_number}[/red]")
            console.print(f"Available modules: 01-{max(curriculum_mapping())}")
            return 1

        module_name = module_mapping[normalized]

        # Confirm reset
        if not args.force:
            if not self._confirm_reset(f"This will reset module {normalized} ({module_name}) to its pristine state.\n"
                                       "Your current notebook is kept as a backup next to it."):
                console.print("[cyan]Reset cancelled.[/cyan]")
                return 0

        return self._reset_single_module(module_number, exercise=exercise)
